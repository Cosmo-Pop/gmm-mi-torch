"""Information held by the latent space of a VAE, from its encoder outputs.

For an encoder distribution q(z|x) that is a Gaussian with diagonal
covariance, and a N(0, I) prior, `latent_information` returns, in nats: the
mean Kullback-Leibler divergence of each latent's encoder distribution from
the prior; the mutual information I(x; z_j) of each latent with the data;
the total correlation of the latents; and their combination
I(x; z) = sum_j I(x; z_j) - TC. Only the total correlation uses a mixture
fit (`estimate`); the other terms are averages over the data. Guidance:
docs/latent_notes.md.
"""

import inspect
import math
import warnings
from typing import NamedTuple, Optional

import torch

from .constants import LOG2PI
from .precision import _as_array, _entry_precision, _index_arg
from .selection import _validate_device
from .estimator import estimate


# standard errors by which the mean of (z - mu)^2 / exp(logvar) of a supplied
# draw may differ from 1
_DRAW_TOLERANCE = 5.0

# an I_j that is negative, or above KL_j, by more than _WARN_SIGMAS standard
# errors draws a warning; _WARN_FLOOR is the same in nats where the error is 0
_WARN_SIGMAS = 3.0
_WARN_FLOOR = 1e-4

# the draw of z uses seed + this offset, apart from the streams of `estimate`
_LATENT_DRAW_SEED_OFFSET = 20_000

# settings of the total-correlation fit where they differ from `estimate`'s
# own defaults; design notes: latent_information, settings of the fit
_TC_DEFAULTS = {'preprocess': 'gaussianise',
                'init_type': 'randomized_kmeans',
                'max_components': 80}

# arguments of `estimate` that `latent_information` sets itself, and those
# that `tc_settings` may set
_TC_RESERVED = ('X', 'quantity', 'seed', 'device', 'dtype', 'return_k',
                'return_fit')
_TC_ARGUMENTS = frozenset(inspect.signature(estimate).parameters) \
    - frozenset(_TC_RESERVED)


class LatentInformation(NamedTuple):
    """
    Result of `latent_information` (a tuple); every value is in nats.

    Parameters
    ----------
    kl, kl_se : torch.Tensor of shape (d,)
        Mean over the data of KL[q(z_j|x) || N(0, 1)] for each latent, and
        its standard error. Exact; an upper limit on I(x; z_j).
    information, information_se : torch.Tensor of shape (d,)
        I(x; z_j) with the marginal q(z_j) taken as the mixture of all N
        encoder Gaussians, and its standard error. Biased low at finite N.
    information_loo : torch.Tensor of shape (d,)
        The same with each draw's own Gaussian left out of the mixture
        (leave-one-out), which is biased high and has a heavy upper tail;
        where it stands above `information`, N may be too small for that
        latent.
    tc : float
        Total correlation of the drawn latents; 0 for a single latent.
    tc_std : float or None
        Its bootstrap standard deviation, as returned by `estimate`; 0 for
        a single latent.
    tc_k : int
        Number of mixture components the fit selected; 0 for a single
        latent, for which no fit is made.
    total : float
        Sum of `information` minus `tc`, which is I(x; z).
    total_se : float or None
        Standard error of `total`: that of the sum of `information` and
        `tc_std`, combined as if independent. None when `tc_std` is None.
    """
    kl: torch.Tensor
    kl_se: torch.Tensor
    information: torch.Tensor
    information_se: torch.Tensor
    information_loo: torch.Tensor
    tc: float
    tc_std: Optional[float]
    tc_k: int
    total: float
    total_se: Optional[float]


def _check_latent_inputs(mu, logvar, z=None):
    """
    Check the encoder outputs, and that a supplied draw belongs to them.

    Parameters
    ----------
    mu, logvar : torch.Tensor
        Encoder means and log-variances, expected with shape (N, d).
    z : torch.Tensor, optional
        Latents supplied as a draw from q(z|x).

    Raises
    ------
    ValueError
        If the shapes are not (N, d) with N > d and equal, if a value of
        `mu`, `logvar` or `z` is not finite, if exp(logvar) is zero or
        infinite at float64, or if the mean of (z - mu)^2 / exp(logvar)
        differs from 1 by more than `_DRAW_TOLERANCE` standard errors for
        any latent.
    """
    if mu.dim() != 2 or logvar.shape != mu.shape:
        raise ValueError(
            f"mu and logvar must both have shape (N, d), one row per sample "
            f"and one column per latent; found mu {tuple(mu.shape)} and "
            f"logvar {tuple(logvar.shape)}")
    N, d = mu.shape
    if N <= d:
        raise ValueError(
            f"mu has shape {(N, d)}, which is {N} samples of {d} latents; "
            f"the arrays may be transposed")
    if not (torch.isfinite(mu).all() and torch.isfinite(logvar).all()):
        raise ValueError("mu and logvar contain NaN or infinite values")
    variance = logvar.exp()
    if not torch.isfinite(variance).all() or (variance == 0).any():
        raise ValueError(
            "exp(logvar) is zero or infinite at float64 for some entries; "
            "logvar must be the logarithm of a variance")
    if z is None:
        return
    if z.shape != mu.shape:
        raise ValueError(
            f"z must have the shape of mu, {(N, d)}; found {tuple(z.shape)}")
    if not torch.isfinite(z).all():
        raise ValueError("z contains NaN or infinite values")
    scaled = ((z - mu) ** 2 / logvar.exp()).mean(0)
    tolerance = _DRAW_TOLERANCE * math.sqrt(2.0 / N)
    if ((scaled - 1.0).abs() > tolerance).any():
        raise ValueError(
            f"z is not a draw from this mu and logvar: the mean of "
            f"(z - mu)^2 / exp(logvar) should be 1 for every latent and is "
            f"{[round(value, 3) for value in scaled.tolist()]}. Either z "
            f"belongs to another model or another ordering of the samples, "
            f"or z is the mean mu itself, or logvar is not the logarithm of "
            f"the variance. Leave z out to have a draw made.")


def _per_latent_kl(mu, logvar):
    """
    Mean KL[q(z_j|x) || N(0, 1)] of each latent.

    Parameters
    ----------
    mu, logvar : torch.Tensor of shape (N, d)
        Encoder means and log-variances.

    Returns
    -------
    mean, standard_error : torch.Tensor of shape (d,)
        The mean over the data and its standard error, in nats.
    """
    kl = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1.0)
    return kl.mean(0), kl.std(0) / math.sqrt(kl.shape[0])


def _per_latent_information(mu, logvar, z, chunk):
    """
    Integrand of I(x; z_j) for every sample and latent.

    The integrand is log q(z_j|x_n) - log q(z_j) at the draw z_nj. With
    q(z_j) the mixture of all N encoder Gaussians the mean is biased low
    (each draw is scored under a mixture that contains its own component);
    with the draw's own component left out it is biased high.

    Parameters
    ----------
    mu, logvar, z : torch.Tensor of shape (N, d)
        Encoder means, log-variances and one draw per sample.
    chunk : int
        Draws scored at once; the working array is (chunk, N).

    Returns
    -------
    full, leave_one_out : torch.Tensor of shape (N, d)
        The integrand under the full and the leave-one-out mixture, in nats.
    """
    N, d = mu.shape
    full, leave_one_out = torch.empty_like(z), torch.empty_like(z)
    for j in range(d):
        mu_j, logvar_j, z_j = mu[:, j], logvar[:, j], z[:, j]
        log_q_own = -0.5 * ((z_j - mu_j) ** 2 / logvar_j.exp() + logvar_j
                            + LOG2PI)
        for start in range(0, N, chunk):
            rows = torch.arange(start, min(start + chunk, N), device=z.device)
            log_q_components = -0.5 * (
                (z_j[rows, None] - mu_j[None, :]) ** 2
                / logvar_j.exp()[None, :] + logvar_j[None, :] + LOG2PI)
            log_q_full = torch.logsumexp(log_q_components, 1) - math.log(N)
            log_q_components[torch.arange(len(rows)), rows] = -math.inf
            log_q_leave_one_out = (torch.logsumexp(log_q_components, 1)
                                   - math.log(N - 1))
            full[rows, j] = log_q_own[rows] - log_q_full
            leave_one_out[rows, j] = log_q_own[rows] - log_q_leave_one_out
    return full, leave_one_out


def _warn_if_inconsistent(kl, kl_se, information, information_se):
    """
    Warn about values of I_j that no draw from the encoder can give.

    Parameters
    ----------
    kl, kl_se : torch.Tensor of shape (d,)
        Mean KL_j and its standard error.
    information, information_se : torch.Tensor of shape (d,)
        I_j under the full mixture and its standard error.

    Warns
    -----
    RuntimeWarning
        If I_j is negative, or exceeds KL_j, by more than `_WARN_SIGMAS`
        standard errors for any latent.
    """
    negative = information < -(_WARN_SIGMAS * information_se + _WARN_FLOOR)
    excess_se = torch.hypot(kl_se, information_se)
    above = information - kl > _WARN_SIGMAS * excess_se + _WARN_FLOOR
    found = []
    if negative.any():
        found.append(f"is negative for latent(s) "
                     f"{torch.nonzero(negative).flatten().tolist()}")
    if above.any():
        found.append(f"exceeds KL_j for latent(s) "
                     f"{torch.nonzero(above).flatten().tolist()}")
    if found:
        # 4: this helper -> latent_information -> _entry_precision -> caller
        warnings.warn(
            f"I_j {' and '.join(found)}, by more than {_WARN_SIGMAS:g} "
            f"standard errors. Neither should happen for one draw per "
            f"sample from the encoder: check that z, if supplied, was "
            f"drawn from this mu and logvar.",
            RuntimeWarning, stacklevel=4)


def _total_correlation_settings(tc_settings):
    """
    Build the arguments for the total-correlation call of `estimate`.

    Parameters
    ----------
    tc_settings : dict or None
        The caller's settings, laid over `_TC_DEFAULTS`.

    Returns
    -------
    dict
        Keyword arguments for `estimate`.

    Raises
    ------
    ValueError
        If `tc_settings` is not a dict, names an argument that
        `latent_information` sets itself, or names one that `estimate` does
        not have.
    """
    if tc_settings is None:
        return dict(_TC_DEFAULTS)
    if not isinstance(tc_settings, dict):
        raise ValueError(f"tc_settings must be a dict of arguments for "
                         f"estimate, or None; found "
                         f"{type(tc_settings).__name__}")
    reserved = sorted(set(tc_settings) & set(_TC_RESERVED))
    if reserved:
        raise ValueError(f"tc_settings may not set {reserved}: "
                         f"latent_information sets these itself")
    unknown = sorted(set(tc_settings) - _TC_ARGUMENTS)
    if unknown:
        raise ValueError(f"tc_settings names {unknown}, which estimate does "
                         f"not have as argument(s)")
    return {**_TC_DEFAULTS, **tc_settings}


@_entry_precision
def latent_information(mu, logvar, z=None, seed=0, device='cpu',
                       dtype=torch.float64, chunk=512, tc_settings=None):
    """
    Information held by the latents of a VAE, from its encoder outputs.

    For a Gaussian encoder with diagonal covariance and a N(0, I) prior:
    the mean KL divergence of each latent from the prior (exact), the mutual
    information I(x; z_j) of each latent with the data, the total
    correlation (TC) of the latents, and I(x; z) = sum_j I(x; z_j) - TC.

    Parameters
    ----------
    mu, logvar : array-like of shape (n_samples, n_latents)
        Encoder means and log-variances on a held-out set.
    z : array-like of shape (n_samples, n_latents), optional
        Latents drawn from q(z|x), one draw per sample; drawn with `seed`
        if not given. Not the means `mu`.
    seed : int, default=0
        Seed of the draw of `z` and of the total-correlation fit.
    device : str or torch.device, default='cpu'
        Device for all terms, as in `estimate`.
    dtype : torch.dtype, default=torch.float64
        Precision of the total-correlation fit, as in `estimate`. The other
        terms are always computed at float64.
    chunk : int, default=512
        Draws scored at once for I(x; z_j); the working array is
        (chunk, n_samples) at float64.
    tc_settings : dict, optional
        Arguments for `estimate(z, 'TC', ...)`, laid over the defaults used
        here: preprocess='gaussianise', init_type='randomized_kmeans' and
        max_components=80. See Notes.

    Returns
    -------
    LatentInformation
        A named tuple of `kl`, `kl_se`, `information`, `information_se` and
        `information_loo` (CPU float64 tensors of shape (n_latents,)), and
        `tc`, `tc_std`, `tc_k`, `total` and `total_se`; all in nats. With a
        single latent no fit is made: `tc` and `tc_std` are 0 and `tc_k`
        is 0.

    Raises
    ------
    ValueError
        Before anything is computed: `mu` and `logvar` not of one shape
        (n_samples, n_latents) with more samples than latents; NaN or
        infinite values; a `z` of another shape, or one that is not a draw
        from `mu` and `logvar`; an unsupported `dtype` or `device`; a
        `chunk` below 1; a `tc_settings` that is not a dict, sets an
        argument this function sets itself, or names one `estimate` does
        not have. And as in `estimate`, for the values in `tc_settings`
        and the size of the data: these are raised by `estimate`, whose
        messages call the latents `X`, before the per-latent terms are
        computed.
    TypeError
        A non-integer `seed` or `chunk`; and as in `estimate`.
    RuntimeError
        As in `estimate`, for the total-correlation fit.

    Warns
    -----
    RuntimeWarning
        If I(x; z_j) is negative, or exceeds the KL term of its latent, by
        more than three standard errors; if the total-correlation fit
        selects `max_components` components, so that the limit may bind;
        and as in `estimate`, whose messages call the latents `X`.

    Notes
    -----
    On what the encoder must be, how many samples are needed, the cost, the
    accuracy of each term and the checks a user can make:
    docs/latent_notes.md in the repository,
    https://github.com/Cosmo-Pop/gmm-mi-torch/blob/main/docs/latent_notes.md
    """
    device = _validate_device(device)
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"dtype must be torch.float32 or torch.float64; "
                         f"found {dtype}")
    seed = _index_arg(seed, 'seed')
    chunk = _index_arg(chunk, 'chunk', minimum=1)
    settings = _total_correlation_settings(tc_settings)
    mu = torch.as_tensor(_as_array(mu)).to(dtype=torch.float64, device=device)
    logvar = torch.as_tensor(_as_array(logvar)).to(dtype=torch.float64,
                                                   device=device)
    if z is not None:
        z = torch.as_tensor(_as_array(z)).to(dtype=torch.float64,
                                             device=device)
    _check_latent_inputs(mu, logvar, z)
    if z is None:
        # drawn on the CPU, so that the draw is the same on every device
        generator = torch.Generator(device='cpu').manual_seed(
            seed + _LATENT_DRAW_SEED_OFFSET)
        noise = torch.randn(mu.shape, generator=generator,
                            dtype=torch.float64, device='cpu')
        z = mu + (0.5 * logvar).exp() * noise.to(device)
    N, d = mu.shape
    kl, kl_se = _per_latent_kl(mu, logvar)
    # the fit goes first: `estimate` checks its arguments at entry, so a
    # wrong setting fails before the N^2 pass over the samples is spent
    if d == 1:
        tc, tc_std, tc_k = 0.0, 0.0, 0
    else:
        tc, tc_std, tc_k = estimate(z, 'TC', seed=seed, device=device,
                                    dtype=dtype, return_k=True, **settings)
        if settings.get('fixed_components_number') is None \
                and tc_k >= settings['max_components']:
            # 3: latent_information -> _entry_precision -> caller
            warnings.warn(
                f"the total-correlation fit selected k = {tc_k}, the "
                f"largest number of components tried, so TC may be limited "
                f"by the fit; rerun with a larger max_components in "
                f"tc_settings.", RuntimeWarning, stacklevel=3)
    full, leave_one_out = _per_latent_information(mu, logvar, z, chunk)
    information = full.mean(0)
    information_se = full.std(0) / math.sqrt(N)
    _warn_if_inconsistent(kl, kl_se, information, information_se)
    information_sum_se = full.sum(1).std().item() / math.sqrt(N)
    return LatentInformation(
        kl=kl.cpu(), kl_se=kl_se.cpu(),
        information=information.cpu(), information_se=information_se.cpu(),
        information_loo=leave_one_out.mean(0).cpu(),
        tc=tc, tc_std=tc_std, tc_k=tc_k,
        total=information.sum().item() - tc,
        total_se=None if tc_std is None
        else math.hypot(information_sum_se, tc_std))
