<!-- markdownlint-disable -->

<a href="../../gmm_mi_torch/latent.py"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `latent.py`

Information held by the latent space of a VAE, from its encoder outputs.

For an encoder distribution q(z|x) that is a Gaussian with diagonal
covariance, and a N(0, I) prior, `latent_information` returns, in nats: the
mean Kullback-Leibler divergence of each latent's encoder distribution from
the prior; the mutual information I(x; z_j) of each latent with the data;
the total correlation of the latents; and their combination
I(x; z) = sum_j I(x; z_j) - TC. Only the total correlation uses a mixture
fit (`estimate`); the other terms are averages over the data. Guidance:
[docs/latent_notes.md](../latent_notes.md).

**On this page:** [`latent_information`](#function-latent_information) · [`LatentInformation`](#class-latentinformation)

---

<a href="../../gmm_mi_torch/latent.py#L52"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `LatentInformation`

```python
LatentInformation(
    kl: torch.Tensor,
    kl_se: torch.Tensor,
    information: torch.Tensor,
    information_se: torch.Tensor,
    information_loo: torch.Tensor,
    tc: float,
    tc_std: Optional[float],
    tc_k: int,
    total: float,
    total_se: Optional[float],
)
```

Result of `latent_information` (a tuple); every value is in nats.

### Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `kl`, `kl_se` | `torch.Tensor of shape (d,)` | Mean over the data of KL[q(z_j\|x) \|\| N(0, 1)] for each latent, and its standard error. Exact; an upper limit on I(x; z_j). |
| `information`, `information_se` | `torch.Tensor of shape (d,)` | I(x; z_j) with the marginal q(z_j) taken as the mixture of all N encoder Gaussians, and its standard error. Biased low at finite N. |
| `information_loo` | `torch.Tensor of shape (d,)` | The same with each draw's own Gaussian left out of the mixture (leave-one-out), which is biased high and has a heavy upper tail; where it stands above `information`, N may be too small for that latent. |
| `tc` | `float` | Total correlation of the drawn latents; 0 for a single latent. |
| `tc_std` | `float or None` | Its bootstrap standard deviation, as returned by `estimate`; 0 for a single latent. |
| `tc_k` | `int` | Number of mixture components the fit selected; 0 for a single latent, for which no fit is made. |
| `total` | `float` | Sum of `information` minus `tc`, which is I(x; z). |
| `total_se` | `float or None` | Standard error of `total`: that of the sum of `information` and `tc_std`, combined as if independent. None when `tc_std` is None. |

---

<a href="../../gmm_mi_torch/latent.py#L286"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `latent_information`

```python
latent_information(
    mu,
    logvar,
    z=None,
    seed=0,
    device='cpu',
    dtype=torch.float64,
    chunk=512,
    tc_settings=None,
)
```

Information held by the latents of a VAE, from its encoder outputs.

For a Gaussian encoder with diagonal covariance and a N(0, I) prior:
the mean KL divergence of each latent from the prior (exact), the mutual
information I(x; z_j) of each latent with the data, the total
correlation (TC) of the latents, and I(x; z) = sum_j I(x; z_j) - TC.

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `mu`, `logvar` | `array-like of shape (n_samples, n_latents)` | - | Encoder means and log-variances on a held-out set. |
| `z` | `array-like of shape (n_samples, n_latents), optional` | `None` | Latents drawn from q(z\|x), one draw per sample; drawn with `seed` if not given. Not the means `mu`. |
| `seed` | `int` | `0` | Seed of the draw of `z` and of the total-correlation fit. |
| `device` | `str or torch.device` | `'cpu'` | Device for all terms, as in `estimate`. |
| `dtype` | `torch.dtype` | `torch.float64` | Precision of the total-correlation fit, as in `estimate`. The other terms are always computed at float64. |
| `chunk` | `int` | `512` | Draws scored at once for I(x; z_j); the working array is (chunk, n_samples) at float64. |
| `tc_settings` | `dict, optional` | `None` | Arguments for `estimate(z, 'TC', ...)`, laid over the defaults used here: preprocess='gaussianise', init_type='randomized_kmeans' and max_components=80. See Notes. |

### Returns

| Return Value | Type | Description |
|--------------|------|-------------|
| - | `LatentInformation` | A named tuple of `kl`, `kl_se`, `information`, `information_se` and `information_loo` (CPU float64 tensors of shape (n_latents,)), and `tc`, `tc_std`, `tc_k`, `total` and `total_se`; all in nats. With a single latent no fit is made: `tc` and `tc_std` are 0 and `tc_k` is 0. |

### Raises

- `ValueError`: Before anything is computed: `mu` and `logvar` not of one shape (n_samples, n_latents) with more samples than latents; NaN or infinite values; a `z` of another shape, or one that is not a draw from `mu` and `logvar`; an unsupported `dtype` or `device`; a `chunk` below 1; a `tc_settings` that is not a dict, sets an argument this function sets itself, or names one `estimate` does not have. And as in `estimate`, for the values in `tc_settings` and the size of the data: these are raised by `estimate`, whose messages call the latents `X`, before the per-latent terms are computed.
- `TypeError`: A non-integer `seed` or `chunk`; and as in `estimate`.
- `RuntimeError`: As in `estimate`, for the total-correlation fit.

### Warns

- `RuntimeWarning`: If I(x; z_j) is negative, or exceeds the KL term of its latent, by more than three standard errors; if the total-correlation fit selects `max_components` components, so that the limit may bind; and as in `estimate`, whose messages call the latents `X`.

### Notes

On what the encoder must be, how many samples are needed, the cost, the
accuracy of each term and the checks a user can make:
[docs/latent_notes.md](../latent_notes.md) in the repository,
https://github.com/Cosmo-Pop/gmm-mi-torch/blob/main/docs/latent_notes.md

---

_This file was generated by `docs/make_api_docs.py` from the docstrings; edit the docstrings, not this file._
