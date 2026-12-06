"""Tests for the torch GMM-MI port, following the conventions of
gmm_mi/tests/test_sample.py (analytic targets, sigma-band assertions)."""

import math
import os
import warnings

import numpy as np
import pytest
import torch

import gmm_mi_torch.estimator
from gmm_mi_torch import chunking, constants, em, gaussian, precision, selection
from gmm_mi_torch import latent
from gmm_mi_torch import estimate, estimate_categorical, latent_information

_PACKAGE_MODULES = (constants, precision, chunking, gaussian, em, selection,
                    gmm_mi_torch.estimator, latent)


def _patch_everywhere(monkeypatch, name, value):
    """monkeypatch.setattr(module, name, value) on every gmm_mi_torch module
    that binds `name`. Since the module split (0.10.0) a name is bound in
    the module that defines it and in each module that imports it; patching
    all of them reaches whichever binding the code under test reads, as one
    patch did when everything lived in estimator.py."""
    mods = [m for m in _PACKAGE_MODULES if hasattr(m, name)]
    assert mods, name
    for m in mods:
        monkeypatch.setattr(m, name, value)


def _set_everywhere(name, value):
    """`_patch_everywhere` for the tests that assign and restore by hand."""
    mods = [m for m in _PACKAGE_MODULES if hasattr(m, name)]
    assert mods, name
    for m in mods:
        setattr(m, name, value)

SIGMAS = 3


def test_MI_gaussian_analytic():
    # bivariate Gaussian: analytic MI = -0.5 log(1 - rho^2)
    rho = 0.6
    cov = np.array([[1.0, rho], [rho, 1.0]])
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], cov, 10000)
    analytic_mi = -0.5 * np.log(1 - rho ** 2)
    mi_mean, mi_std = estimate(X, 'MI', protocol='batched', max_components=3)
    assert (analytic_mi >= mi_mean - SIGMAS * mi_std) and \
           (analytic_mi <= mi_mean + SIGMAS * mi_std)


def test_TC_gaussian_analytic():
    # d-dimensional Gaussian: TC = -0.5 log det(correlation matrix).
    # The estimator sees one finite dataset, so the correct target is the
    # TC of the *sample* covariance, not the population value.
    rng = np.random.default_rng(1)
    d = 4
    A = rng.normal(size=(d, d)) * 0.4 + np.eye(d)
    cov = A @ A.T
    X = rng.multivariate_normal(np.zeros(d), cov, 10000)
    S = np.cov(X.T)
    Ds = np.diag(1 / np.sqrt(np.diag(S)))
    analytic_tc = -0.5 * np.log(np.linalg.det(Ds @ S @ Ds))
    tc_mean, tc_std = estimate(X, 'TC', protocol='batched', max_components=3)
    assert (analytic_tc >= tc_mean - SIGMAS * tc_std) and \
           (analytic_tc <= tc_mean + SIGMAS * tc_std)


def test_TC_independent_is_zero():
    # mutually independent variables: TC consistent with zero
    rng = np.random.default_rng(2)
    X = rng.normal(size=(10000, 4))
    tc_mean, tc_std = estimate(X, 'TC', protocol='batched', max_components=3)
    assert tc_mean <= SIGMAS * max(tc_std, 1e-4) + 5e-3


def test_cMI_independent_conditioner():
    # cMI(X;Y|Z) with Z independent of (X,Y) must equal MI(X;Y)
    rho = 0.6
    cov = np.array([[1.0, rho], [rho, 1.0]])
    rng = np.random.default_rng(3)
    X2 = rng.multivariate_normal([0, 0], cov, 10000)
    Xc = np.hstack([X2, rng.normal(size=(10000, 1))])
    analytic_mi = -0.5 * np.log(1 - rho ** 2)
    cmi_mean, cmi_std = estimate(Xc, 'cMI', protocol='batched', max_components=3)
    assert (analytic_mi >= cmi_mean - SIGMAS * cmi_std) and \
           (analytic_mi <= cmi_mean + SIGMAS * cmi_std)


def test_TC_invariance_under_marginal_transforms():
    # TC is invariant under per-variable diffeomorphisms
    rng = np.random.default_rng(4)
    rho = 0.7
    cov = np.array([[1.0, rho], [rho, 1.0]])
    Z = rng.multivariate_normal([0, 0], cov, 10000)
    S = np.cov(Z.T)
    Ds = np.diag(1 / np.sqrt(np.diag(S)))
    tc_target = -0.5 * np.log(np.linalg.det(Ds @ S @ Ds))
    from scipy.stats import norm, rankdata
    X = Z.copy()
    X[:, 1] = np.exp(0.5 * Z[:, 1])          # warp one marginal
    X = np.column_stack([norm.ppf(rankdata(X[:, i]) / (X.shape[0] + 1))
                         for i in range(2)])  # gaussianise back
    tc_mean, tc_std = estimate(X, 'TC', protocol='batched', max_components=3)
    assert (tc_target >= tc_mean - SIGMAS * tc_std) and \
           (tc_target <= tc_mean + SIGMAS * tc_std)


def test_KL_gaussian_analytic():
    # KL between the two 1D Gaussian marginals, both orders:
    # KL[N(m1,s1)||N(m2,s2)] = log(s2/s1) + (s1^2+(m1-m2)^2)/(2 s2^2) - 1/2
    rho, mu2, s2 = 0.5, 1.0, 1.5
    cov = np.array([[1.0, rho * s2], [rho * s2, s2 ** 2]])
    rng = np.random.default_rng(5)
    X = rng.multivariate_normal([0.0, mu2], cov, 10000)
    kl_f = np.log(s2) + (1.0 + mu2 ** 2) / (2 * s2 ** 2) - 0.5
    kl_r = -np.log(s2) + (s2 ** 2 + mu2 ** 2) / 2.0 - 0.5
    for quantity, target in (('KL_forward', kl_f), ('KL_reverse', kl_r)):
        kl_mean, kl_std = estimate(X, quantity, protocol='batched', max_components=3)
        assert (target >= kl_mean - SIGMAS * kl_std) and \
               (target <= kl_mean + SIGMAS * kl_std)


def test_categorical_MI_analytic():
    # continuous-categorical MI, near-balanced categories; target from
    # 1D quadrature with the empirical category weights
    rng = np.random.default_rng(8)
    N = 10000
    Y = rng.integers(0, 2, N)
    X = rng.normal(2.0 * Y, 1.0)
    pi = np.array([1 - Y.mean(), Y.mean()])          # empirical weights,
    grid = np.linspace(-8, 12, 40001)                # matching the estimator
    p0 = np.exp(-0.5 * grid ** 2) / np.sqrt(2 * np.pi)
    p1 = np.exp(-0.5 * (grid - 2.0) ** 2) / np.sqrt(2 * np.pi)
    pbar = pi[0] * p0 + pi[1] * p1
    mi_target = (pi[0] * np.trapezoid(p0 * np.log(p0 / pbar), grid)
                 + pi[1] * np.trapezoid(p1 * np.log(p1 / pbar), grid))
    mi_mean, mi_std = estimate_categorical(X, Y, max_components=3)
    assert (mi_target >= mi_mean - SIGMAS * mi_std) and \
           (mi_target <= mi_mean + SIGMAS * mi_std)


def test_gaussianise_warped_marginals():
    # TC is invariant under per-variable diffeomorphisms; gaussianise must
    # recover the pre-warp sample-covariance TC from exp/cubic/tanh warps
    rng = np.random.default_rng(6)
    d = 3
    A = rng.normal(size=(d, d)) * 0.4 + np.eye(d)
    cov = A @ A.T
    Z = rng.multivariate_normal(np.zeros(d), cov, 10000)
    S = np.cov(Z.T)
    Ds = np.diag(1 / np.sqrt(np.diag(S)))
    tc_target = -0.5 * np.log(np.linalg.det(Ds @ S @ Ds))
    X = np.column_stack([np.exp(Z[:, 0]), Z[:, 1] ** 3, np.tanh(Z[:, 2])])
    tc_mean, tc_std = estimate(X, 'TC', preprocess='gaussianise', max_components=3)
    assert (tc_target >= tc_mean - SIGMAS * tc_std) and \
           (tc_target <= tc_mean + SIGMAS * tc_std)


def _three_component_data(N=10000, seed=9):
    rng = np.random.default_rng(seed)
    weights = np.array([0.3, 0.4, 0.3])
    means = np.array([[-2.0, -2.0], [0.0, 1.5], [2.5, -1.0]])
    covs = np.array([[[1.0, 0.6], [0.6, 1.0]],
                     [[0.5, -0.3], [-0.3, 0.8]],
                     [[0.9, 0.4], [0.4, 0.6]]])
    counts = rng.multinomial(N, weights)
    X = np.concatenate([rng.multivariate_normal(means[c], covs[c], counts[c])
                        for c in range(3)])
    rng.shuffle(X)
    return X


def test_aic_bic_select_sensible_k():
    # on well-separated 3-component data, AIC and BIC should both land on
    # (or immediately next to) the true component count
    X = _three_component_data()
    for metric_method in ('aic', 'bic'):
        _, _, k = estimate(X, 'MI', protocol='batched', max_components=6,
                           metric_method=metric_method, return_k=True)
        # pinned exact value (all four matrix legs agree); the v0.4.0
        # final-state rescoring of the criterion must not move the argmin
        assert k == 3, f"{metric_method} selected k={k}"


def test_fixed_k_matches_batched():
    # fixing k to the batched-selection result must reproduce it (sigma band)
    rho = 0.6
    cov = np.array([[1.0, rho], [rho, 1.0]])
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], cov, 10000)
    mi_b, std_b, k_b = estimate(X, 'MI', protocol='batched', max_components=3,
                                return_k=True)
    mi_f, std_f, k_f = estimate(X, 'MI', fixed_components_number=k_b,
                                return_k=True)
    assert k_f == k_b
    assert abs(mi_b - mi_f) <= SIGMAS * max(std_b, std_f)


def test_init_types_gaussian_analytic():
    # every ported init type must recover the analytic Gaussian MI
    rho = 0.6
    cov = np.array([[1.0, rho], [rho, 1.0]])
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], cov, 10000)
    analytic_mi = -0.5 * np.log(1 - rho ** 2)
    for init_type in ('minmax', 'kmeans', 'randomized_kmeans'):
        mi_mean, mi_std = estimate(X, 'MI', protocol='batched', max_components=3,
                                   init_type=init_type)
        assert (analytic_mi >= mi_mean - SIGMAS * mi_std) and \
               (analytic_mi <= mi_mean + SIGMAS * mi_std), init_type


def test_categorical_MI_imbalanced():
    # empirical category weights: P(Y=1)=0.25; quadrature target with the
    # true pi, MC-sampled Y so the estimator sees the empirical counts
    rng = np.random.default_rng(10)
    N = 20000
    Y = (rng.random(N) < 0.25).astype(int)
    X = rng.normal(2.0 * Y, 1.0)
    pi = np.array([1 - Y.mean(), Y.mean()])          # empirical weights
    grid = np.linspace(-8, 12, 40001)
    p0 = np.exp(-0.5 * grid ** 2) / np.sqrt(2 * np.pi)
    p1 = np.exp(-0.5 * (grid - 2.0) ** 2) / np.sqrt(2 * np.pi)
    pbar = pi[0] * p0 + pi[1] * p1
    mi_target = (pi[0] * np.trapezoid(p0 * np.log(p0 / pbar), grid)
                 + pi[1] * np.trapezoid(p1 * np.log(p1 / pbar), grid))
    mi_mean, mi_std = estimate_categorical(X, Y, max_components=3)
    assert (mi_target >= mi_mean - SIGMAS * mi_std) and \
           (mi_target <= mi_mean + SIGMAS * mi_std)


# ----------------------------------------------------------------------
# extended suite (added tests; the 12 above and their tolerances unchanged)
# ----------------------------------------------------------------------

def test_MI_sequential_analytic():
    # analytic Gaussian MI, but selected via GMM-MI's original sequential
    # (increment-k, threshold + patience early-stop) protocol
    rho = 0.6
    cov = np.array([[1.0, rho], [rho, 1.0]])
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], cov, 10000)
    analytic_mi = -0.5 * np.log(1 - rho ** 2)
    mi_mean, mi_std = estimate(X, 'MI', protocol='sequential', max_components=3)
    assert (analytic_mi >= mi_mean - SIGMAS * mi_std) and \
           (analytic_mi <= mi_mean + SIGMAS * mi_std)


def test_sequential_early_stop_k_regression():
    # regression pinning the k the sequential early-stop returns on the
    # 3-component data. This pins observed behaviour (identical on CPU fp64
    # and CUDA fp32); it does NOT assert the returned k is "correct".
    X = _three_component_data()
    _, _, k = estimate(X, 'MI', protocol='sequential', max_components=6,
                       return_k=True)
    assert k == 3


def test_cMI_dependent_conditioner():
    # trivariate unit-variance Gaussian with rho_XY=0.5, rho_XZ=0.6,
    # rho_YZ=0.4; here the conditioner Z is dependent on both X and Y, so
    # conditioning genuinely changes the association. Targets are the analytic
    # Gaussian values (pinned, used as given, not re-derived here):
    #   I(X;Y|Z) = 0.0671910473 nats,  I(X;Y) = 0.1438410362 nats.
    rho_xy, rho_xz, rho_yz = 0.5, 0.6, 0.4
    cov = np.array([[1.0, rho_xy, rho_xz],
                    [rho_xy, 1.0, rho_yz],
                    [rho_xz, rho_yz, 1.0]])
    rng = np.random.default_rng(11)
    X = rng.multivariate_normal([0, 0, 0], cov, 10000)
    cmi_target, mi_target = 0.0671910473, 0.1438410362
    cmi_mean, cmi_std = estimate(X, 'cMI', protocol='batched', max_components=3)
    assert (cmi_target >= cmi_mean - SIGMAS * cmi_std) and \
           (cmi_target <= cmi_mean + SIGMAS * cmi_std)
    mi_mean, mi_std = estimate(X[:, :2], 'MI', protocol='batched',
                               max_components=3)
    assert (mi_target >= mi_mean - SIGMAS * mi_std) and \
           (mi_target <= mi_mean + SIGMAS * mi_std)


def test_TC_multimodal_vs_MC_target():
    # total correlation of a genuinely multimodal 3-variable mixture: three
    # asymmetric, non-collinear components with distinct anisotropic
    # covariances. This is fit under the DEFAULT responsibility init (as in
    # test_aic_bic_select_sensible_k), with metric_method='bic' selecting the
    # true k=3; a collinear/isotropic well-separated layout would instead
    # defeat the default init and collapse to k=1. Target is the population TC
    # of the true model, from Monte Carlo at standard error ~1.4e-4 (pinned
    # ground truth, drawn from the true model, used as given):
    TC_TARGET = 1.092080
    weights = np.array([0.3, 0.4, 0.3])
    means = np.array([[-2.0, -2.0, -1.0],
                      [0.0, 1.5, 2.0],
                      [2.5, -1.0, -1.5]])
    covs = np.array([[[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 0.8]],
                     [[0.6, -0.2, 0.1], [-0.2, 0.7, -0.3], [0.1, -0.3, 0.9]],
                     [[0.9, 0.4, -0.2], [0.4, 0.8, 0.2], [-0.2, 0.2, 0.7]]])
    rng = np.random.default_rng(9)
    counts = rng.multinomial(12000, weights)
    X = np.concatenate([rng.multivariate_normal(means[c], covs[c], counts[c])
                        for c in range(3)])
    rng.shuffle(X)
    tc_mean, tc_std = estimate(X, 'TC', protocol='batched', max_components=6,
                               metric_method='bic')
    assert (TC_TARGET >= tc_mean - SIGMAS * tc_std) and \
           (TC_TARGET <= tc_mean + SIGMAS * tc_std)


def test_KL_nongaussian_marginals_vs_quadrature():
    # KL between the two 1D marginals of the suite's asymmetric 3-component
    # data; each marginal is itself a genuine 3-mode (non-Gaussian) mixture.
    # Fit under the DEFAULT responsibility init with metric_method='bic'
    # selecting k=3. Targets are the true-marginal KLs from 1D quadrature to
    # 7 sig figs (pinned, used as given):
    #   KL[p(x0)||p(x1)] = 0.1725434 nats, KL[p(x1)||p(x0)] = 0.1309184 nats.
    X = _three_component_data()
    for quantity, target in (('KL_forward', 0.1725434),
                             ('KL_reverse', 0.1309184)):
        kl_mean, kl_std = estimate(X, quantity, protocol='batched',
                                   max_components=6, metric_method='bic')
        assert (target >= kl_mean - SIGMAS * kl_std) and \
               (target <= kl_mean + SIGMAS * kl_std), quantity


def test_nchunk_parity_fp64():
    # sample-dimension chunking must reproduce the single-pass path to
    # floating-point reduction order (ulp-level at fp64). Forced to fp64
    # regardless of the harness dtype, with a tight absolute tolerance;
    # device follows the harness so parity is checked on CPU and CUDA.
    rng = np.random.default_rng(0)
    cov = np.array([[1.0, 0.6], [0.6, 1.0]])
    X = rng.multivariate_normal([0, 0], cov, 4000)
    common = dict(protocol='batched', max_components=3, n_bootstrap=20,
                  dtype=torch.float64)
    m0, s0 = estimate(X, 'MI', n_chunk=None, **common)
    m1, s1 = estimate(X, 'MI', n_chunk=512, **common)
    assert abs(m0 - m1) <= 1e-9
    assert abs(s0 - s1) <= 1e-9


def test_category_weights_uniform_regression():
    # near-balanced two-category data; category_weights='uniform' must
    # reproduce the Part-2 balanced reference MI (pinned, used as given):
    # 0.3463397165 nats.
    rng = np.random.default_rng(8)
    N = 10000
    Y = rng.integers(0, 2, N)
    X = rng.normal(2.0 * Y, 1.0)
    ref = 0.3463397165
    mi_mean, mi_std = estimate_categorical(X, Y, max_components=3,
                                           category_weights='uniform')
    assert (ref >= mi_mean - SIGMAS * mi_std) and \
           (ref <= mi_mean + SIGMAS * mi_std)


def test_categorical_MI_three_categories():
    # continuous-categorical MI with three categories; target from 1D
    # quadrature with the empirical category weights (as the estimator uses)
    rng = np.random.default_rng(12)
    N = 15000
    Y = rng.integers(0, 3, N)
    centres = np.array([0.0, 3.0, 6.0])
    X = rng.normal(centres[Y], 1.0)
    pi = np.array([(Y == c).mean() for c in range(3)])
    grid = np.linspace(-8, 14, 60001)
    ps = [np.exp(-0.5 * (grid - centres[c]) ** 2) / np.sqrt(2 * np.pi)
          for c in range(3)]
    pbar = sum(pi[c] * ps[c] for c in range(3))
    mi_target = sum(pi[c] * np.trapezoid(ps[c] * np.log(ps[c] / pbar), grid)
                    for c in range(3))
    mi_mean, mi_std = estimate_categorical(X, Y, max_components=4)
    assert (mi_target >= mi_mean - SIGMAS * mi_std) and \
           (mi_target <= mi_mean + SIGMAS * mi_std)


def test_mc_chunk_not_dividing_n_bootstrap():
    # mc_chunk=7 does not divide n_bootstrap=50 (the final MC chunk is size 1);
    # the chunked integration must still recover the analytic Gaussian MI
    rho = 0.6
    cov = np.array([[1.0, rho], [rho, 1.0]])
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], cov, 10000)
    analytic_mi = -0.5 * np.log(1 - rho ** 2)
    mi_mean, mi_std = estimate(X, 'MI', protocol='batched', max_components=3,
                               n_bootstrap=50, mc_chunk=7)
    assert (analytic_mi >= mi_mean - SIGMAS * mi_std) and \
           (analytic_mi <= mi_mean + SIGMAS * mi_std)


def test_invalid_argument_paths():
    # the three documented error paths each raise ValueError
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], np.eye(2), 200)
    Y = rng.integers(0, 2, 200)
    # gaussianise is rejected for the (non-invariant) KL quantities
    with pytest.raises(ValueError):
        estimate(X, 'KL_forward', preprocess='gaussianise', max_components=2)
    # unknown preprocess
    with pytest.raises(ValueError):
        estimate(X, 'MI', preprocess='whiten', max_components=2)
    # unknown category_weights
    with pytest.raises(ValueError):
        estimate_categorical(X[:, 0], Y, category_weights='inverse',
                             max_components=2)


def test_bootstrap_large_n_fallback(monkeypatch):
    # for N above torch.multinomial's 2**24 category cap the uniform bootstrap
    # falls back to a per-replicate histogram of float64-uniform index draws
    # (v0.7.0; a 32-bit randint before). Monkeypatch the cap down to exercise
    # the fallback at small N, and check it is distributionally consistent with
    # the multinomial path: both cover the analytic MI, and their means agree
    # within the combined bootstrap error.
    rho = 0.6
    cov = np.array([[1.0, rho], [rho, 1.0]])
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], cov, 5000)
    analytic_mi = -0.5 * np.log(1 - rho ** 2)
    m_mn, s_mn = estimate(X, 'MI', protocol='batched', max_components=3, seed=1)
    _patch_everywhere(monkeypatch, '_MULTINOMIAL_MAX_CATEGORIES', 8)
    m_ri, s_ri = estimate(X, 'MI', protocol='batched', max_components=3, seed=1)
    # the patch took effect: the fallback's resample stream differs from the
    # multinomial one, so the same-seed estimates are not identical
    assert m_ri != m_mn
    assert abs(analytic_mi - m_mn) <= SIGMAS * s_mn
    assert abs(analytic_mi - m_ri) <= SIGMAS * s_ri
    combined = (s_mn ** 2 + s_ri ** 2) ** 0.5
    assert abs(m_mn - m_ri) <= SIGMAS * combined


@pytest.mark.skipif(not os.environ.get('GMM_MI_OFFLINE'),
                    reason='bootstrap-sigma calibration; offline only, not CI')
def test_bootstrap_sigma_calibration_offline():
    # GMM-MI-paper-style errorbar calibration. Over many independent datasets
    # the analytic MI should fall within +-1 bootstrap sigma ~68% of the time
    # and +-2 sigma ~95%. Bounds are loose (a few dozen repeats are noisy);
    # the measured coverage is reported in gb10_report.md. Not part of the CI
    # set (gated on GMM_MI_OFFLINE).
    rho = 0.6
    cov = np.array([[1.0, rho], [rho, 1.0]])
    analytic_mi = -0.5 * np.log(1 - rho ** 2)
    n_rep = 40
    within1 = within2 = 0
    for r in range(n_rep):
        rng = np.random.default_rng(1000 + r)
        X = rng.multivariate_normal([0, 0], cov, 5000)
        m, s = estimate(X, 'MI', protocol='batched', max_components=3, seed=r)
        z = abs(m - analytic_mi) / s
        within1 += int(z <= 1.0)
        within2 += int(z <= 2.0)
    cov1, cov2 = within1 / n_rep, within2 / n_rep
    assert 0.45 <= cov1 <= 0.90, cov1
    assert 0.80 <= cov2 <= 1.0, cov2


def test_return_fit_model():
    # return_fit exposes the selected model refitted on the full data;
    # attributes must be self-consistent and samples must reproduce the
    # data's covariance. Added for the notebook plotting API.
    rho = 0.6
    cov = np.array([[1.0, rho], [rho, 1.0]])
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], cov, 5000)
    mi_mean, mi_std, k, fit = estimate(X, 'MI', max_components=3,
                                       return_k=True, return_fit=True)
    assert fit.n_components == len(fit.weights_) == k
    assert abs(fit.weights_.sum() - 1.0) < 1e-5
    assert fit.means_.shape == (k, 2)
    assert fit.covariances_.shape == (k, 2, 2)
    S = fit.sample(200_000, seed=3)
    assert S.shape == (200_000, 2)
    assert np.allclose(np.cov(S.T), cov, atol=0.05)
    assert np.isfinite(fit.score_samples(X[:100])).all()


def test_auto_chunk_sizing(monkeypatch):
    # CPU keeps the historical default (capped at the item count); CUDA takes
    # the budget fraction of what the process can still allocate: physical
    # free memory plus torch's cached-but-free blocks, capped by a
    # per-process memory fraction when one is set.
    # There is no replicate floor: the 32-replicate floor only
    # bound when memory was tight, exactly where it over-requested, and its
    # fixed_bytes-blind cap still opened with a guaranteed-OOM attempt.
    E = gmm_mi_torch.estimator
    assert chunking._auto_chunk(100, 10**6, 'cpu') == 8
    assert chunking._auto_chunk(3, 10**6, 'cpu') == 3
    state = {'free': 2 * 10**9, 'total': 4 * 10**9, 'reserved': 0,
             'allocated': 0, 'frac': 1.0}
    monkeypatch.setattr(torch.cuda, 'mem_get_info',
                        lambda dev=None: (state['free'], state['total']))
    monkeypatch.setattr(torch.cuda, 'memory_reserved',
                        lambda dev=None: state['reserved'])
    monkeypatch.setattr(torch.cuda, 'memory_allocated',
                        lambda dev=None: state['allocated'])
    def frac_getter(dev):
        # the real getter rejects an unindexed device: the code must resolve
        # 'cuda' / torch.device('cuda') to an index before asking
        assert isinstance(dev, int) or dev.index is not None, dev
        return state['frac']
    monkeypatch.setattr(torch.cuda, 'get_per_process_memory_fraction',
                        frac_getter)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    assert chunking._auto_chunk(1000, 10**7, 'cuda') == 100
    assert chunking._auto_chunk(1000, 10**9, 'cuda') == 1          # no floor
    assert chunking._auto_chunk(1000, 10**10, 'cuda') == 1
    assert chunking._auto_chunk(20, 10**6, 'cuda') == 20
    # the tight regime with a fixed term (K=1, d=8: features ~12 replicates'
    # worth): the first attempt stays inside the budget fraction
    bpi, fixed = 5_700_000, 67_100_000
    for free in (30, 36, 44, 60):
        state['free'] = free * bpi
        n = chunking._auto_chunk(1000, bpi, 'cuda', fixed_bytes=fixed)
        assert n >= 1 and n * bpi + fixed <= 0.5 * state['free'] + bpi
    state['free'] = 2 * 10**9
    # cached-but-free blocks count as allocatable
    state.update(free=10**9, reserved=1.5 * 10**9, allocated=5 * 10**8)
    assert chunking._auto_chunk(1000, 10**7, 'cuda') == 100
    # a per-process memory fraction caps what the process may allocate
    state.update(free=3 * 10**9, reserved=0, allocated=2 * 10**8, frac=0.25)
    assert chunking._auto_chunk(1000, 10**7, 'cuda') == 40     # (0.25*4e9 - 2e8)/2/1e7
    # unindexed 'cuda' and torch.device('cuda') resolve the current device
    assert chunking._auto_chunk(1000, 10**7, torch.device('cuda')) == 40
    state['frac'] = 1.0
    with pytest.raises(ValueError):
        chunking._resolve_chunk('big', 10, 1, 'cpu')
    with pytest.raises(ValueError):
        chunking._resolve_chunk(0, 10, 1, 'cpu')


def test_em_chunk_parity_fp64():
    # em_chunk only partitions independent replicates, so 'auto' and any
    # fixed value must agree to reduction-order precision. mc_chunk is held
    # fixed so the MC sample stream is identical. Forced to fp64; device
    # follows the harness.
    rng = np.random.default_rng(0)
    cov = np.array([[1.0, 0.6], [0.6, 1.0]])
    X = rng.multivariate_normal([0, 0], cov, 4000)
    common = dict(protocol='batched', max_components=3, n_bootstrap=20,
                  dtype=torch.float64, mc_chunk=4)
    m0, s0 = estimate(X, 'MI', em_chunk=3, **common)
    m1, s1 = estimate(X, 'MI', em_chunk='auto', **common)
    m2, s2 = estimate(X, 'MI', em_chunk=1000, **common)
    assert abs(m0 - m1) <= 1e-9 and abs(m0 - m2) <= 1e-9
    assert abs(s0 - s1) <= 1e-9 and abs(s0 - s2) <= 1e-9


def test_mc_chunk_auto_within_mc_noise():
    # same fits, different MC sample stream per chunking: agreement at the
    # Monte-Carlo noise level, well inside the bootstrap errorbar. The
    # fixed chunking is 3 so it differs from 'auto' on EVERY leg (CPU
    # 'auto'=8, CUDA 'auto'=20 here): the v0.3.0 version compared
    # mc_chunk=8 against CPU 'auto'=8, which is bitwise the same run and
    # could never fail on the documented default pytest invocation.
    rng = np.random.default_rng(0)
    cov = np.array([[1.0, 0.6], [0.6, 1.0]])
    X = rng.multivariate_normal([0, 0], cov, 10000)
    common = dict(protocol='batched', max_components=3, n_bootstrap=20,
                  em_chunk=8)
    m0, s0 = estimate(X, 'MI', mc_chunk=3, **common)
    m1, s1 = estimate(X, 'MI', mc_chunk='auto', **common)
    assert abs(m0 - m1) < 5e-3
    assert abs(s0 - s1) < 5e-3


def test_chunk_oom_fallback(monkeypatch):
    # a CUDA out-of-memory error inside a chunk halves the chunk and retries:
    # the result is unchanged and a RuntimeWarning is raised (CPU-only test;
    # the error is injected)
    E = gmm_mi_torch.estimator
    orig = em._em_fit_core
    calls = []

    def flaky(X, s, *args, **kwargs):
        calls.append(s.shape[0])
        if s.shape[0] > 4:
            raise torch.cuda.OutOfMemoryError("synthetic")
        return orig(X, s, *args, **kwargs)

    rng = np.random.default_rng(0)
    X = torch.as_tensor(rng.multivariate_normal([0, 0], [[1.0, 0.6], [0.6, 1.0]], 2000))
    g = torch.Generator().manual_seed(0)
    w0, mu0, cov0 = em._init_params(X, 3, 16, 1e-6, generator=g)
    s = torch.ones(16, X.shape[0], dtype=X.dtype)
    ref = E.em_fit(X, s, w0, mu0, cov0, em_chunk=4)
    _patch_everywhere(monkeypatch, '_em_fit_core', flaky)
    with pytest.warns(RuntimeWarning):
        out = E.em_fit(X, s, w0, mu0, cov0, em_chunk=16)
    assert calls[:3] == [16, 8, 4]
    for a, b in zip(ref, out):
        assert torch.equal(a, b)


def test_unstandardised_collinear_fp32_regression():
    # float32 used to abort with a Cholesky error on strongly correlated
    # unstandardised pairs (beta-tester failure mode): covariance entries of
    # order 1e4 round to an indefinite matrix, and an absolute reg_covar=1e-6
    # is 1000x too small to save it. With internal standardisation (plus the
    # escalation fallback) the fit must complete.
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 5000)
    X_raw = np.column_stack([x * 100 + 500,
                             x * 100 + 500 + rng.normal(0, 0.1, 5000)])
    m_raw, s_raw = estimate(X_raw, 'MI', dtype=torch.float32, n_bootstrap=8,
                            max_components=8)
    assert np.isfinite(m_raw) and np.isfinite(s_raw)
    assert m_raw > 3.0        # near-collinear pair: MI is large


def test_mi_affine_invariance_fp64():
    # MI is exactly invariant under per-variable affine maps; at float64 the
    # rounding of the map is far below EM's sensitivity on a well-conditioned
    # pair, so raw and rescaled inputs must agree tightly
    rho = 0.6
    cov = np.array([[1.0, rho], [rho, 1.0]])
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], cov, 5000)
    common = dict(max_components=3, n_bootstrap=10, dtype=torch.float64)
    m1, s1 = estimate(X, 'MI', **common)
    m2, s2 = estimate(X * [10.0, 0.1] + [100.0, -5.0], 'MI', **common)
    assert abs(m1 - m2) < 1e-6
    assert abs(s1 - s2) < 1e-6


def test_kl_shared_affine_invariance():
    # KL between the two 1D marginals is invariant under a common affine map
    # of both columns; the internal standardisation must therefore share one
    # scale between the columns for the KL quantities.
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(0.0, 1.0, 6000),
                         rng.normal(0.5, 1.3, 6000)])
    common = dict(max_components=3, n_bootstrap=10)
    k1, _ = estimate(X, 'KL_forward', **common)
    k2, _ = estimate(X * 3.0 + 7.0, 'KL_forward', **common)
    assert k1 > 0.05          # the marginals genuinely differ
    assert abs(k1 - k2) < 5e-3


def test_return_fit_original_units():
    # the fit runs on standardised data; the returned model must be in the
    # caller's units, including strongly mismatched column scales
    rho = 0.6
    cov = np.array([[1.0, rho], [rho, 1.0]])
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], cov, 5000) * [10.0, 0.1] + [100.0, -5.0]
    _, _, fit = estimate(X, 'MI', max_components=3, n_bootstrap=5,
                         return_fit=True)
    S = fit.sample(200_000, seed=3)
    C_data, C_fit = np.cov(X.T), np.cov(S.T)
    assert np.allclose(C_fit, C_data, rtol=0.1, atol=1e-3)
    mean_fit = (fit.weights_[:, None] * fit.means_).sum(0)
    assert np.allclose(mean_fit, X.mean(0), atol=[0.5, 0.005])


def test_chol_escalation_recovers():
    # a slightly indefinite covariance must be repaired by escalating
    # diagonal regularisation, with a RuntimeWarning, not abort; the
    # returned covariance is the repaired one, so cov == L @ L^T holds
    E = gmm_mi_torch.estimator
    cov = torch.tensor([[[[1.0, 1.0 + 1e-6], [1.0 + 1e-6, 1.0]]]],
                       dtype=torch.float64)
    with pytest.warns(RuntimeWarning):
        L, cov_r = gaussian._chol(cov)
    assert torch.isfinite(L).all()
    assert torch.allclose(cov_r, L @ L.transpose(-2, -1), atol=1e-12)
    assert not torch.equal(cov_r, cov)


def test_gemm_step_matches_legacy_step_fp64():
    # one EM step: the GEMM kernels must reproduce the legacy kernels to
    # reduction-order precision at float64 (CPU)
    E = gmm_mi_torch.estimator
    torch.manual_seed(0)
    X = torch.randn(1500, 3, dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    w, mu, cov = em._init_params(X, 4, 6, 1e-6, generator=g)
    s = torch.rand(6, 1500, dtype=torch.float64) + 0.5
    chol, cov = gaussian._chol(cov)
    logw = torch.log(w.clamp_min(1e-300))
    Xr = X.expand(6, 1500, 3)
    lj = logw.unsqueeze(1) + E.log_gauss(Xr, mu, chol)
    ll_n = torch.logsumexp(lj, -1)
    resp_l = torch.exp(lj - ll_n.unsqueeze(-1))
    ll_l = (s * ll_n).sum(1) / s.sum(1)
    wl, mul, covl = em._m_step(Xr, resp_l.clone(), s, 1e-6)
    F = em._features(X)
    resp_g, ll_g = em._estep_gemm(F, s, w, mu, cov)
    assert (resp_g - resp_l).abs().max() < 1e-12
    assert (ll_g - ll_l).abs().max() < 1e-12
    wg, mug, covg = em._mstep_gemm(F, resp_g, s, 1e-6, 3)
    assert (wg - wl).abs().max() < 1e-12
    assert (mug - mul).abs().max() < 1e-12
    assert (covg - covl).abs().max() < 1e-12
    ll_c, wc, muc, covc = em._em_step_gemm_nchunked(X, s, w, mu, cov, 1e-6, 400)
    assert (ll_c - ll_g).abs().max() < 1e-12
    assert (covc - covg).abs().max() < 1e-12


def test_gemm_legacy_estimate_parity_fp64(monkeypatch):
    # full estimate(): both kernels, same seed, must agree at float64. The
    # trajectories differ only by floating-point reduction order, so the
    # convergence stop can flip by at most a knife-edge iteration.
    E = gmm_mi_torch.estimator
    rng = np.random.default_rng(0)
    cov = np.array([[1.0, 0.6], [0.6, 1.0]])
    X2 = rng.multivariate_normal([0, 0], cov, 4000)
    X3 = rng.multivariate_normal([0, 0, 0], np.eye(3), 3000)
    # the kernel switch took effect: _features is called by the GEMM kernels
    # only
    feature_calls = []
    orig_features = em._features

    def spy_features(X):
        feature_calls.append(1)
        return orig_features(X)
    _patch_everywhere(monkeypatch, '_features', spy_features)
    for X, quantity, kw in [
            (X2, 'MI', dict(protocol='batched', max_components=3)),
            (X2, 'MI', dict(protocol='batched', max_components=3, n_chunk=700)),
            (X3, 'TC', dict(protocol='sequential', max_components=2)),
    ]:
        out, n_features = {}, {}
        for kernel in ('gemm', 'legacy'):
            _patch_everywhere(monkeypatch, '_EM_KERNEL', kernel)
            feature_calls.clear()
            out[kernel] = estimate(X, quantity, n_bootstrap=10, return_k=True,
                                   dtype=torch.float64, **kw)
            n_features[kernel] = len(feature_calls)
        _patch_everywhere(monkeypatch, '_EM_KERNEL', 'gemm')
        assert n_features['gemm'] > 0 and n_features['legacy'] == 0, n_features
        mg, sg, kg = out['gemm']
        ml, sl, kl = out['legacy']
        assert kg == kl
        assert abs(mg - ml) < 1e-6
        assert abs(sg - sl) < 1e-6


def test_mstep_covariance_floor():
    # float32 moment accumulation can round M2 - m1^2 below the reg_covar
    # floor for a component collapsed onto near-duplicate points; the M-step
    # must restore the floor on the diagonal
    E = gmm_mi_torch.estimator
    Nk = torch.tensor([[100.0]], dtype=torch.float64)
    m1, M2 = 1.0, 1.0 - 2e-6            # variance -2e-6 before regularisation
    S = torch.tensor([[[m1, M2]]], dtype=torch.float64) * 100.0
    ssum = torch.tensor([100.0])
    w, mu, cov = em._mstep_from_moments(S, Nk, ssum, 1e-6, 1, torch.float64)
    assert cov[0, 0, 0, 0].item() >= 1e-6


def test_chol_corrupted_component_recovers():
    # covariances observed in a failing beta-test fit: a component whose
    # diagonal has gone negative (so a mean-based bump scale would be
    # negative and never heal it), and a non-finite component. Both must be
    # repaired with a RuntimeWarning, not abort.
    E = gmm_mi_torch.estimator
    neg = torch.tensor([[[[-1.59e-6, -7.6e-8], [-7.6e-8, 1.03e-6]]]],
                       dtype=torch.float64)
    with pytest.warns(RuntimeWarning):
        L, _ = gaussian._chol(neg)
    assert torch.isfinite(L).all()
    nan = torch.tensor([[[[float('nan'), 0.0], [0.0, 1.0]]]],
                       dtype=torch.float64)
    with pytest.warns(RuntimeWarning):
        L, nan_r = gaussian._chol(nan)
    assert torch.isfinite(L).all()
    assert torch.isfinite(nan_r).all()


def test_chol_write_back_invariant_and_warning_counts():
    # the repaired covariance returned by _chol must equal L @ L^T for every
    # component (dead -> identity, non-finite -> identity, indefinite ->
    # escalated); when a batch holds both a non-finite and an indefinite
    # component, BOTH warnings must fire (the non-finite reset used to be
    # swallowed whenever escalation also ran), with per-event counts
    E = gmm_mi_torch.estimator
    cov = torch.tensor([[[[float('nan'), 0.0], [0.0, 1.0]],   # non-finite
                         [[-0.5, 0.0], [0.0, 1.0]],           # indefinite
                         [[0.0, 0.0], [0.0, 0.0]],            # dead
                         [[2.0, 0.3], [0.3, 1.0]]]],          # healthy
                       dtype=torch.float64)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        L, cov_r = gaussian._chol(cov)
    msgs = [str(w.message) for w in rec
            if issubclass(w.category, RuntimeWarning)]
    assert any('1 non-finite' in m for m in msgs), msgs
    assert any('1 covariance factorisation' in m for m in msgs), msgs
    assert torch.allclose(cov_r, L @ L.transpose(-2, -1), atol=1e-12)
    eye = torch.eye(2, dtype=torch.float64)
    assert torch.equal(cov_r[0, 0], eye)       # non-finite reset
    assert torch.equal(cov_r[0, 2], eye)       # dead padding
    assert torch.equal(cov_r[0, 3], cov[0, 3])  # healthy untouched


def test_mc_integrand_consistent_after_repair():
    # the MC stage sampled the joint under the REPAIRED
    # factor but scored marginals from the RAW covariance, mixing two
    # mixtures. With the write-back, an independent (diagonal) repaired
    # mixture must give an MI integrand of ~0: the marginals refactorised
    # from the written-back covariance describe the sampled joint exactly.
    E = gmm_mi_torch.estimator
    cov = torch.tensor([[[[-0.5, 0.0], [0.0, 1.0]]]], dtype=torch.float64)
    with pytest.warns(RuntimeWarning):
        chol, cov_r = gaussian._chol(cov)
    w = torch.ones(1, 1, dtype=torch.float64)
    mu = torch.zeros(1, 1, 2, dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    pts = E.gmm_sample(w, mu, chol, 20_000, generator=g)
    v = E._integrand_MI(pts, w, mu, cov_r, chol).mean().item()
    assert abs(v) < 1e-10


def test_legacy_nchunk_mstep_covariance_floor():
    # float32 rounding of the shifted moments can push a collapsed
    # component's variance below the reg_covar floor (observed live on the
    # GB10); the chunked legacy M-step must restore the floor. The inputs
    # below give a pre-fix variance of -1.2e-4 (true variance 2.5e-7).
    E = gmm_mi_torch.estimator
    X = torch.tensor([[1.0], [1.0 + 1e-3]] * 50, dtype=torch.float32)
    w = torch.ones(1, 1, dtype=torch.float32)
    mu = torch.tensor([[[-30.0]]], dtype=torch.float32)
    chol, _ = gaussian._chol(torch.ones(1, 1, 1, 1, dtype=torch.float32))
    logw = torch.zeros(1, 1, dtype=torch.float32)
    s = torch.ones(1, X.shape[0], dtype=torch.float32)
    _, _, _, cov2 = em._em_step_nchunked(X, s, w, mu, chol, logw, 1e-6, 16)
    assert cov2[0, 0, 0, 0].item() >= np.float32(1e-6) * (1 - 1e-6)


def test_sequential_patience_reset_exhaustion_and_nan(monkeypatch):
    # the patience counter never reset on improvement and
    # the selected k assumed the misses were trailing; exhaustion returned
    # max_components regardless of scores; an all-NaN metric crashed with
    # KeyError(0). All three paths, with a scripted metric sequence.
    E = gmm_mi_torch.estimator
    X = torch.zeros(10, 2)

    def scripted(metrics):
        def stub(X, K, *args, **kwargs):
            return metrics[K - 1], (f'w{K}', f'mu{K}', f'cov{K}')
        return stub

    # improve@1, flat@2, improve@3, flat@4+: patience=2 must survive the
    # single miss at k=2 and select k=3 (the old counter returned k=2)
    _patch_everywhere(monkeypatch, '_cv_fit_for_k',
                                scripted([1.0, 1.0, 2.0, 2.0, 2.0]))
    k, params, _ = E.select_sequential(X, max_components=5, patience=2)
    assert k == 3 and params[0] == 'w3'
    # exhaustion without an early stop: the best-scoring k wins, not
    # max_components
    _patch_everywhere(monkeypatch, '_cv_fit_for_k', scripted([1.0, 2.0, 1.5]))
    k, params, _ = E.select_sequential(X, max_components=3, patience=5)
    assert k == 2 and params[0] == 'w2'
    # all-NaN metrics: a clear error instead of history[0]
    _patch_everywhere(monkeypatch, '_cv_fit_for_k', scripted([float('nan')] * 3))
    with pytest.raises(RuntimeError, match='metric'):
        E.select_sequential(X, max_components=3, patience=1)


def test_seed_controls_cv_folds(monkeypatch):
    # the seed was never forwarded to _cv_masks (hardcoded
    # 42) although the docstring promises seed controls the CV splits
    E = gmm_mi_torch.estimator
    t0, v0 = selection._cv_masks(100, 2, 1, torch.float64, seed=0)
    t1, v1 = selection._cv_masks(100, 2, 1, torch.float64, seed=1)
    assert not torch.equal(v0, v1)
    seen = []
    orig = selection._cv_masks

    def spy(N, n_folds, n_inits, dtype, seed=42, **kw):
        seen.append(seed)
        return orig(N, n_folds, n_inits, dtype, seed=seed, **kw)

    _patch_everywhere(monkeypatch, '_cv_masks', spy)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    for s in (7, 8):
        estimate(X, 'MI', max_components=2, n_bootstrap=2, seed=s,
                 mc_samples=1000)
    assert len(seen) == 2 and seen[0] != seen[1]
    assert all(s != 42 for s in seen)


def test_fold_feasibility_validation():
    # degenerate CV settings must fail fast with a clear ValueError instead
    # of a NaN cascade into far-away Index/KeyErrors
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 2))
    with pytest.raises(ValueError, match='n_folds'):
        estimate(X, 'MI', n_folds=1, max_components=2)
    with pytest.raises(ValueError, match='n_folds'):
        estimate(X[:3], 'MI', n_folds=5, max_components=2)
    Y = np.array([0] * 48 + [1] * 2)
    with pytest.raises(ValueError, match='category'):
        estimate_categorical(X[:, 0], Y, n_folds=3, max_components=2)


def test_entry_argument_validation():
    # typos and malformed inputs raise at entry, before minutes of compute
    # (and not via bare asserts, which vanish under python -O)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    Y = rng.integers(0, 2, 200)
    with pytest.raises(ValueError, match='protocol'):
        estimate(X, 'MI', protocol='Sequential', max_components=2)
    with pytest.raises(ValueError, match='quantity'):
        estimate(X, 'mi', max_components=2)
    with pytest.raises(ValueError, match='columns'):
        estimate(np.hstack([X, X[:, :1]]), 'MI', max_components=2)
    with pytest.raises(ValueError, match='columns'):
        estimate(X, 'cMI', max_components=2)
    with pytest.raises(ValueError, match='2-D'):
        estimate(X[:, 0], 'MI', max_components=2)
    with pytest.raises(ValueError, match='n_chunk'):
        estimate(X, 'MI', n_chunk=0, max_components=2)
    with pytest.raises(ValueError, match='protocol'):
        estimate_categorical(X[:, 0], Y, protocol='batch', max_components=2)
    with pytest.raises(ValueError, match='single column'):
        estimate_categorical(X, Y, max_components=2)
    with pytest.raises(ValueError, match='same length'):
        estimate_categorical(X[:100, 0], Y, max_components=2)
    # counts and floors that used to fail deep inside EM with opaque torch
    # errors (or silently return garbage: max_iter=0 returned the random
    # init, n_bootstrap=-1 was treated as 0, reg_covar<=0 fitted collapsed
    # components) must raise at entry under the argument's own name
    with pytest.raises(ValueError, match='max_iter'):
        estimate(X, 'MI', max_iter=0, max_components=2)
    with pytest.raises(ValueError, match='reg_covar'):
        estimate(X, 'MI', reg_covar=0.0, max_components=2)
    with pytest.raises(ValueError, match='reg_covar'):
        estimate(X, 'MI', reg_covar=-1e-6, max_components=2)
    with pytest.raises(ValueError, match='mc_samples'):
        estimate(X, 'MI', mc_samples=0, max_components=2)
    with pytest.raises(TypeError, match='mc_samples'):
        estimate(X, 'MI', mc_samples=1e5, max_components=2)
    with pytest.raises(ValueError, match='max_components'):
        estimate(X, 'MI', max_components=0)
    with pytest.raises(ValueError, match='n_inits'):
        estimate(X, 'MI', n_inits=0, max_components=2)
    with pytest.raises(ValueError, match='fixed_components_number'):
        estimate(X, 'MI', fixed_components_number=0)
    with pytest.raises(ValueError, match='fixed_components_number'):
        estimate(X, 'MI', fixed_components_number=-1)
    with pytest.raises(ValueError, match='threshold_components'):
        estimate(X, 'MI', threshold_components=-1.0, max_components=2)
    with pytest.raises(ValueError, match='n_bootstrap'):
        estimate(X, 'MI', n_bootstrap=-1, max_components=2)
    with pytest.raises(TypeError, match='n_bootstrap'):
        estimate(X, 'MI', n_bootstrap=3.0, max_components=2)
    with pytest.raises(TypeError, match='n_folds'):
        estimate(X, 'MI', n_folds=2.5, max_components=2)
    with pytest.raises(ValueError, match='max_iter'):
        estimate_categorical(X[:, 0], Y, max_iter=0, max_components=2)
    with pytest.raises(TypeError, match='mc_samples'):
        estimate_categorical(X[:, 0], Y, mc_samples=1e4, max_components=2)
    with pytest.raises(ValueError, match='reg_covar'):
        estimate_categorical(X[:, 0], Y, reg_covar=0.0, max_components=2)


def test_metric_method_validated_with_fixed_k():
    # the fixed-k shortcut used to skip the protocol/metric_method
    # compatibility rules entirely, so typos ran silently
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    Y = rng.integers(0, 2, 200)
    with pytest.raises(ValueError, match='metric_method'):
        estimate(X, 'MI', fixed_components_number=2, metric_method='bogus')
    with pytest.raises(ValueError, match='metric_method'):
        estimate(X, 'MI', protocol='sequential', fixed_components_number=2,
                 metric_method='aic')
    with pytest.raises(ValueError, match='metric_method'):
        estimate_categorical(X[:, 0], Y, fixed_components_number=2,
                             metric_method='bogus')


def test_numpy_integer_seed():
    # np.int64/np.int32 seeds (what rng.integers yields in seed sweeps)
    # used to crash in _cv_masks with 'TypeError: an integer is required';
    # they must behave exactly like the equal Python int, and a float seed
    # must be rejected under the argument's name
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], [[1, .6], [.6, 1]], 300)
    kw = dict(max_components=2, n_bootstrap=2, mc_samples=1000)
    m0, s0 = estimate(X, 'MI', seed=3, **kw)
    m1, s1 = estimate(X, 'MI', seed=np.int64(3), **kw)
    assert m0 == m1 and s0 == s1
    Y = rng.integers(0, 2, 300)
    m2, _ = estimate_categorical(X[:, 0], Y, seed=np.int32(3), **kw)
    assert np.isfinite(m2)
    with pytest.raises(TypeError, match='seed'):
        estimate(X, 'MI', seed=3.0, **kw)


def test_nonfinite_input_rejected():
    # NaN/inf input was never rejected — gaussianise ranked
    # NaN rows as the largest values (fabricating MI for independent data)
    # and the 'none' path burned max_iter everywhere before a far-away
    # IndexError. Both entry points must refuse it up front.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2))
    for bad in (np.nan, np.inf, -np.inf):
        Xb = X.copy()
        Xb[7, 1] = bad
        with pytest.raises(ValueError, match='non-finite'):
            estimate(Xb, 'MI', max_components=2)
        with pytest.raises(ValueError, match='non-finite'):
            estimate(Xb, 'MI', preprocess='gaussianise', max_components=2)
    Y = rng.integers(0, 2, 400)
    Xc = X[:, 0].copy()
    Xc[3] = np.nan
    with pytest.raises(ValueError, match='non-finite'):
        estimate_categorical(Xc, Y, max_components=2)
    Yf = Y.astype(float)
    Yf[3] = np.nan
    with pytest.raises(ValueError, match='non-finite'):
        estimate_categorical(X[:, 0], Yf, max_components=2)


def test_select_public_guards():
    # the public selection functions skipped _validate_folds, silently
    # returning k=1 with every metric -inf for infeasible folds; and
    # all-non-finite metrics hit the parsimony mask's nonzero()[0] as an
    # opaque IndexError instead of the sequential path's clear RuntimeError
    E = gmm_mi_torch.estimator
    torch.manual_seed(0)
    X20 = torch.randn(20, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match='n_folds'):
        E.select_batched(X20, max_components=3, n_folds=25)
    with pytest.raises(ValueError, match='n_folds'):
        E.select_sequential(X20, max_components=3, n_folds=25)
    Xn = torch.randn(300, 2, dtype=torch.float64)
    Xn[5, 0] = float('nan')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        with pytest.raises(RuntimeError, match='no finite validation metric'):
            E.select_batched(Xn, max_components=2, max_iter=20)


def test_val_ll_empty_fold_minus_inf():
    # an all-zero validation weight row used to score exactly 0.0 (clamped
    # denominator), beating any real negative log-likelihood in the fold
    # argmax; it must lose instead
    E = gmm_mi_torch.estimator
    torch.manual_seed(0)
    X = torch.randn(50, 2, dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    w, mu, cov = em._init_params(X, 2, 2, 1e-6, generator=g)
    s = torch.ones(2, 50, dtype=torch.float64)
    s[1] = 0.0
    v = E.val_ll(X, s, w, mu, cov)
    assert torch.isfinite(v[0])
    assert v[1].item() == -float('inf')


def test_patience_exposed_by_estimate():
    # patience used not to be plumbed through estimate() at all
    rng = np.random.default_rng(0)
    cov = np.array([[1.0, 0.6], [0.6, 1.0]])
    X = rng.multivariate_normal([0, 0], cov, 2000)
    m, s = estimate(X, 'MI', protocol='sequential', max_components=3,
                    patience=2, n_bootstrap=2, mc_samples=1000)
    assert np.isfinite(m)


def test_categorical_selection_pipeline_shared():
    # the categorical selection pipeline is now the same code as estimate's:
    # sequential + metric_method raises (it used to be silently dropped and
    # ran 'valid' selection), and threshold_components / patience are
    # exposed instead of hardcoded
    rng = np.random.default_rng(0)
    N = 600
    Y = rng.integers(0, 2, N)
    X = rng.normal(2.0 * Y, 1.0)
    with pytest.raises(ValueError, match='metric_method'):
        estimate_categorical(X, Y, protocol='sequential',
                             metric_method='bic', max_components=2)
    with pytest.raises(ValueError, match='metric_method'):
        estimate_categorical(X, Y, metric_method='aicc', max_components=2)
    m, _ = estimate_categorical(X, Y, protocol='sequential',
                                max_components=2, threshold_components=1e-4,
                                patience=2, n_bootstrap=2, mc_samples=2000)
    assert np.isfinite(m)


def test_single_bootstrap_std_is_none():
    # n_bootstrap=1 used to return std = NaN (sample std of one element);
    # one replicate has no sample deviation, so std is None as for 0
    rng = np.random.default_rng(0)
    cov = np.array([[1.0, 0.6], [0.6, 1.0]])
    X = rng.multivariate_normal([0, 0], cov, 1000)
    m, s = estimate(X, 'MI', max_components=2, n_bootstrap=1,
                    mc_samples=2000)
    assert np.isfinite(m) and s is None
    Y = rng.integers(0, 2, 1000)
    Xc = rng.normal(2.0 * Y, 1.0)
    m, s = estimate_categorical(Xc, Y, max_components=2, n_bootstrap=1,
                                mc_samples=2000)
    assert np.isfinite(m) and s is None


def test_categorical_bootstrap_large_n_fallback(monkeypatch):
    # the categorical bootstrap used to lack the >2^24 multinomial fallback
    # estimate has (it now lives in the shared _bootstrap_counts); as in
    # test_bootstrap_large_n_fallback, the two paths must agree within the
    # combined bootstrap error
    rng = np.random.default_rng(8)
    N = 4000
    Y = rng.integers(0, 2, N)
    X = rng.normal(2.0 * Y, 1.0)
    common = dict(max_components=3, n_bootstrap=20, mc_samples=20_000, seed=1)
    m_mn, s_mn = estimate_categorical(X, Y, **common)
    _patch_everywhere(monkeypatch,
                      '_MULTINOMIAL_MAX_CATEGORIES', 8)
    m_ri, s_ri = estimate_categorical(X, Y, **common)
    # the patch took effect (a different resample stream, as above)
    assert m_ri != m_mn
    combined = (s_mn ** 2 + s_ri ** 2) ** 0.5
    assert abs(m_mn - m_ri) <= SIGMAS * combined


def test_selection_slices_dead_padding(monkeypatch):
    # the batched protocol returns parameters padded to K=max_components;
    # the dead components used to ride through the bootstrap, refit and MC
    # stages (~6.7x waste at k=3/max=20) and shrink the auto-sized chunks.
    # Every em_fit call after selection must run at the alive count.
    E = gmm_mi_torch.estimator
    seen_K = []
    orig = E.em_fit

    def spy(X, s, w, mu, cov, *args, **kwargs):
        seen_K.append(w.shape[1])
        return orig(X, s, w, mu, cov, *args, **kwargs)

    _patch_everywhere(monkeypatch, 'em_fit', spy)
    rng = np.random.default_rng(0)
    cov = np.array([[1.0, 0.6], [0.6, 1.0]])
    X = rng.multivariate_normal([0, 0], cov, 2000)
    _, _, k, fit = estimate(X, 'MI', protocol='batched', max_components=6,
                            n_bootstrap=3, mc_samples=2000, return_k=True,
                            return_fit=True)
    assert seen_K[0] == 6                      # selection fits all k at once
    assert all(K <= k for K in seen_K[1:])     # refit + bootstrap: alive only
    assert fit.n_components <= k


def test_val_ll_replicate_chunking_and_oom_fallback(monkeypatch):
    # val_ll used to score all replicates in one unguarded shot, outside the
    # em_chunk batching and the OOM retry: chunked scoring must be exact,
    # and an injected OOM must halve the chunk and recover the same result
    E = gmm_mi_torch.estimator
    torch.manual_seed(0)
    X = torch.randn(500, 2, dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    w, mu, cov = em._init_params(X, 3, 12, 1e-6, generator=g)
    s = torch.rand(12, 500, dtype=torch.float64)
    ref = E.val_ll(X, s, w, mu, cov)
    assert torch.allclose(ref, E.val_ll(X, s, w, mu, cov, em_chunk=5),
                          atol=1e-12)
    calls = []
    orig = em._val_ll_core

    def flaky(X, s_val, *args, **kwargs):
        calls.append(s_val.shape[0])
        if s_val.shape[0] > 4:
            raise torch.cuda.OutOfMemoryError("synthetic")
        return orig(X, s_val, *args, **kwargs)

    _patch_everywhere(monkeypatch, '_val_ll_core', flaky)
    with pytest.warns(RuntimeWarning):
        out = E.val_ll(X, s, w, mu, cov, em_chunk=12)
    assert calls[:3] == [12, 6, 3]
    assert torch.allclose(ref, out, atol=1e-12)


def test_init_params_oom_fallback(monkeypatch):
    # _init_params' replicate chunking now runs under the same OOM guard as
    # em_fit: an injected OOM halves the chunk; results are chunk-invariant
    E = gmm_mi_torch.estimator
    torch.manual_seed(0)
    X = torch.randn(1000, 2, dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    ref = em._init_params(X, 3, 16, 1e-6, generator=g, em_chunk=4)
    calls = []
    orig = em._m_step

    def flaky(Xr, resp, s, reg):
        calls.append(resp.shape[0])
        if resp.shape[0] > 4:
            raise torch.cuda.OutOfMemoryError("synthetic")
        return orig(Xr, resp, s, reg)

    _patch_everywhere(monkeypatch, '_m_step', flaky)
    g = torch.Generator().manual_seed(0)
    with pytest.warns(RuntimeWarning):
        out = em._init_params(X, 3, 16, 1e-6, generator=g, em_chunk=16)
    assert calls[:3] == [16, 8, 4]
    for a, b in zip(ref, out):
        assert torch.equal(a, b)


def test_full_precision_pinned_at_kernel_boundary(monkeypatch):
    # direct em_fit/val_ll calls must run under full-precision float32
    # matmuls even when the ambient setting is TF32, and restore the
    # ambient setting afterwards (estimate was already pinned; the kernels
    # used to run under whatever the process had set). On torch >= 2.9 the
    # pin lives in the per-backend fp32_precision settings (the legacy
    # getter reports the ambient legacy value even while pinned), so the
    # probe reads whichever settings the pin actually drives.
    E = gmm_mi_torch.estimator
    seen = []
    orig = em._em_fit_core

    def pinned_state():
        if precision._FP32_KNOBS is not None:
            return tuple(k.fp32_precision for k in precision._FP32_KNOBS)
        return torch.get_float32_matmul_precision()

    target = ('ieee',) * 3 if precision._FP32_KNOBS is not None else 'highest'

    def probe(*args, **kwargs):
        seen.append(pinned_state())
        return orig(*args, **kwargs)

    _patch_everywhere(monkeypatch, '_em_fit_core', probe)
    torch.manual_seed(0)
    X = torch.randn(300, 2, dtype=torch.float32)
    g = torch.Generator().manual_seed(0)
    w, mu, cov = em._init_params(X, 2, 2, 1e-6, generator=g)
    s = torch.ones(2, 300, dtype=torch.float32)
    prev = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('medium')
        E.em_fit(X, s, w, mu, cov)
        assert seen and all(p == target for p in seen)
        assert torch.get_float32_matmul_precision() == 'medium'
        v = E.val_ll(X, s, w, mu, cov)
        assert torch.isfinite(v).all()
        assert torch.get_float32_matmul_precision() == 'medium'
    finally:
        torch.set_float32_matmul_precision(prev)


def test_entry_points_survive_new_fp32_api():
    # once torch >= 2.9's fp32_precision API had been used
    # anywhere in the process, _full_precision's legacy getter raised
    # RuntimeError ('mix of the legacy and new APIs') at EVERY public entry
    # point, even on CPU. The pin must work through the new API and restore
    # the caller's settings exactly (the legacy-setter restore also used to
    # rewrite the mkldnn backend a CUDA-only caller never touched).
    E = gmm_mi_torch.estimator
    if precision._FP32_KNOBS is None:
        pytest.skip('torch < 2.9: no fp32_precision API')
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], [[1, .6], [.6, 1]], 300)
    Y = rng.integers(0, 2, 300)
    saved = torch.backends.cuda.matmul.fp32_precision
    mkldnn_before = torch.backends.mkldnn.matmul.fp32_precision
    try:
        torch.backends.cuda.matmul.fp32_precision = 'tf32'
        # the ambient state that used to crash estimate() on CPU:
        with pytest.raises(RuntimeError):
            torch.get_float32_matmul_precision()
        m, _ = estimate(X, 'MI', max_components=2, n_bootstrap=2,
                        mc_samples=1000)
        assert np.isfinite(m)
        m2, _ = estimate_categorical(X[:, 0], Y, max_components=2,
                                     n_bootstrap=2, mc_samples=1000)
        assert np.isfinite(m2)
        # the caller's own settings survive: cuda.matmul still tf32,
        # mkldnn untouched
        assert torch.backends.cuda.matmul.fp32_precision == 'tf32'
        assert torch.backends.mkldnn.matmul.fp32_precision == mkldnn_before
    finally:
        torch.backends.cuda.matmul.fp32_precision = saved


def test_full_precision_tf32_gemm_result_cuda(monkeypatch):
    # asserts a TF32-sensitive GEMM RESULT inside em_fit rather than a
    # precision flag string (which cannot see whether CUDA GEMMs actually
    # run at full precision), under both the legacy API and (when torch has
    # it) the per-backend fp32_precision API. The probe matrix of
    # 1 + 2**-12 entries rounds to exactly 1 under TF32's 10-bit mantissa,
    # so reduced precision shows up as an O(0.1) error against the fp64
    # reference.
    if not torch.cuda.is_available():
        pytest.skip('needs CUDA: TF32 is a CUDA tensor-core mode')
    E = gmm_mi_torch.estimator
    a = torch.full((256, 256), 1.0 + 2 ** -12, device='cuda')
    ref = (a.double() @ a.double()).float()

    def gemm_err():
        return (a @ a - ref).abs().max().item()

    seen = []
    orig = em._em_fit_core

    def probe(*args, **kwargs):
        seen.append(gemm_err())
        return orig(*args, **kwargs)

    _patch_everywhere(monkeypatch, '_em_fit_core', probe)
    torch.manual_seed(0)
    X = torch.randn(400, 2, dtype=torch.float32, device='cuda')
    g = torch.Generator(device='cuda').manual_seed(0)
    w, mu, cov = em._init_params(X, 2, 2, 1e-6, generator=g)
    s = torch.ones(2, 400, dtype=torch.float32, device='cuda')

    # (a) legacy API: 'high' = TF32 matmuls
    prev = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('high')
        ambient = gemm_err()
        if ambient <= 1e-2:
            pytest.skip('device does not run TF32 matmuls; probe is blind')
        seen.clear()
        E.em_fit(X, s, w, mu, cov)
        assert seen and max(seen) < 1e-3     # full precision inside the pin
        assert gemm_err() > 1e-2             # degraded ambient mode restored
    finally:
        torch.set_float32_matmul_precision(prev)

    # (b) per-backend API (torch >= 2.9)
    if precision._FP32_KNOBS is not None:
        saved = torch.backends.cuda.matmul.fp32_precision
        try:
            torch.backends.cuda.matmul.fp32_precision = 'tf32'
            assert gemm_err() > 1e-2
            seen.clear()
            E.em_fit(X, s, w, mu, cov)
            assert seen and max(seen) < 1e-3
            assert gemm_err() > 1e-2
        finally:
            torch.backends.cuda.matmul.fp32_precision = saved


def test_dataframe_input_accepted():
    # the docstrings promise 'array-like' but torch.as_tensor cannot
    # inspect a pandas DataFrame ("could not determine the shape of object
    # type 'DataFrame'"); the entry points unwrap __array__ containers, so
    # a DataFrame must give bitwise the numpy result
    pd = pytest.importorskip('pandas')
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], [[1, .6], [.6, 1]], 1000)
    kw = dict(max_components=2, n_bootstrap=2, mc_samples=2000)
    m_np, s_np = estimate(X, 'MI', **kw)
    m_df, s_df = estimate(pd.DataFrame(X, columns=['a', 'b']), 'MI', **kw)
    assert m_df == m_np and s_df == s_np
    Y = rng.integers(0, 2, 1000)
    x0 = X[:, 0].copy()      # same memory layout for both calls: a strided
    # column and a Series copy reduce in different orders at the ulp level
    m_c, _ = estimate_categorical(pd.Series(x0), pd.Series(Y), **kw)
    m_n, _ = estimate_categorical(x0, Y, **kw)
    assert m_c == m_n


def test_string_labels_estimate_categorical():
    # string/object labels (morphological class, survey field) used to die
    # inside torch.as_tensor with a raw TypeError; they are factorised via
    # numpy's unique. Labels whose sorted order matches the integer codes
    # must give bitwise the integer-label result, and the degenerate-fold
    # error must name the offending label, not a numeric code.
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], [[1, .6], [.6, 1]], 900)
    Y = rng.integers(0, 3, 900)
    names = np.array(['a0', 'b1', 'c2'])     # sorted order == code order
    kw = dict(max_components=2, n_bootstrap=2, mc_samples=2000)
    m_int, s_int = estimate_categorical(X[:, 0], Y, **kw)
    m_str, s_str = estimate_categorical(X[:, 0], names[Y], **kw)
    assert m_str == m_int and s_str == s_int
    m_lst, _ = estimate_categorical(X[:, 0], list(names[Y]), **kw)
    assert m_lst == m_int
    Ysmall = np.array(['rare'] + ['common'] * 399)
    with pytest.raises(ValueError, match='rare'):
        estimate_categorical(X[:400, 0], Ysmall, max_components=2)


def test_return_k_reports_live_components(monkeypatch):
    # v0.3.0's alive-slice dropped components that died
    # during the CV fit without adjusting the reported k, so return_k said
    # e.g. 6 while the model actually bootstrapped, MC-integrated and
    # returned had 5, with no warning. k must report the live count, and a
    # requested fixed_components_number that lost components must warn.
    E = gmm_mi_torch.estimator
    orig = selection._cv_fit_for_k

    def kill_one(*args, **kwargs):
        metric, (w, mu, cov) = orig(*args, **kwargs)
        w = w.clone()
        w[0] = 0.0                      # one dead component, as EM leaves it
        w = w / w.sum()
        return metric, (w, mu, cov)

    _patch_everywhere(monkeypatch, '_cv_fit_for_k', kill_one)
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], [[1, .6], [.6, 1]], 400)
    with pytest.warns(RuntimeWarning, match='died during the CV fit'):
        m, s, k, fit = estimate(X, 'MI', fixed_components_number=3,
                                n_bootstrap=2, mc_samples=2000,
                                return_k=True, return_fit=True)
    assert k == 2
    assert fit.n_components <= 2
    assert np.isfinite(m)


def test_warning_stacklevels_attribute_to_caller():
    # the gaussianise tie warning and the return_fit warning carried a
    # stacklevel computed without the entry decorator's frame, so both
    # reported estimator.py's wrapper line as their origin; Python's
    # once-per-location filter then collapsed distinct call sites and a
    # module-keyed warnings filter could not match the caller. They must
    # attribute to the caller's own frame.
    E = gmm_mi_torch.estimator
    rng = np.random.default_rng(0)
    Xq = np.column_stack([rng.integers(0, 3, 400).astype(float),
                          rng.normal(size=400)])
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        E.estimate(Xq, 'MI', preprocess='gaussianise', return_fit=True,
                   fixed_components_number=1, n_bootstrap=0, mc_samples=1000)
    mine = [w for w in wl if w.category is RuntimeWarning
            and ('tied values' in str(w.message)
                 or 'return_fit' in str(w.message))]
    assert len(mine) >= 2               # the tie and the return_fit warning
    for w in mine:
        assert os.path.basename(w.filename) == os.path.basename(__file__), \
            f"warning attributed to {w.filename}:{w.lineno}"


def test_requires_grad_input_detached(monkeypatch):
    # an input tensor with requires_grad=True built and
    # retained the full EM autograd graph (peak memory several times the
    # no-grad run, growing with iteration count) and return_fit=True then
    # crashed in FittedGMM on .numpy(). The entry points now run under
    # torch.no_grad() and detach the input; the caller's tensor is untouched.
    E = gmm_mi_torch.estimator
    rng = np.random.default_rng(0)
    Xg = torch.as_tensor(
        rng.multivariate_normal([0, 0], [[1, .6], [.6, 1]], 500)
    ).requires_grad_(True)
    grad_seen = []
    orig = em._em_fit_core

    def probe(*args, **kwargs):
        grad_seen.append(torch.is_grad_enabled())
        return orig(*args, **kwargs)

    _patch_everywhere(monkeypatch, '_em_fit_core', probe)
    m, s, fit = estimate(Xg, 'MI', max_components=2, n_bootstrap=2,
                         mc_samples=2000, return_fit=True)
    assert np.isfinite(m) and np.isfinite(fit.weights_).all()
    assert grad_seen and not any(grad_seen)
    assert Xg.requires_grad and Xg.grad is None
    Y = rng.integers(0, 2, 500)
    m2, _ = estimate_categorical(Xg[:, 0], Y, max_components=2,
                                 n_bootstrap=2, mc_samples=2000)
    assert np.isfinite(m2)


def test_fp32_large_offset_cast_ordering():
    # the cast to the working dtype preceded the internal
    # standardisation, so float64 data with offset/sigma >~ 1e6 was quantised
    # at float32 before the centring could protect it (MI -18% at 1e7,
    # destroyed at 1e8, RuntimeError at timestamp scale). Standardising at
    # float64 first, float32 must now track float64 at every offset.
    rho = 0.9
    cov = np.array([[1.0, rho], [rho, 1.0]])
    rng = np.random.default_rng(0)
    Z = rng.multivariate_normal([0, 0], cov, 2000)
    common = dict(fixed_components_number=1, n_bootstrap=5, mc_samples=20_000)
    for offset in (0.0, 1e6, 1e7, 1e8, 1.7e9):
        X = Z + offset
        m64, _ = estimate(X, 'MI', dtype=torch.float64, **common)
        m32, _ = estimate(X, 'MI', dtype=torch.float32, **common)
        assert abs(m32 - m64) < 0.02, (offset, m32, m64)


def test_entry_pipeline_runs_at_float64(monkeypatch):
    # the rank transform must see float64 data even when dtype=float32:
    # pre-cast input made the tie warning fire spuriously on continuous
    # float32 data at large N and quantised the quantiles
    E = gmm_mi_torch.estimator
    seen = []
    orig = E._rank_gaussianise

    def spy(X, *args, **kwargs):
        seen.append(X.dtype)
        return orig(X, *args, **kwargs)

    _patch_everywhere(monkeypatch, '_rank_gaussianise', spy)
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], [[1, .6], [.6, 1]], 500)
    estimate(X, 'MI', preprocess='gaussianise', dtype=torch.float32,
             max_components=2, n_bootstrap=2, mc_samples=1000)
    assert seen == [torch.float64]


def test_tie_warning_ignores_micro_blocks():
    # float32-NATIVE continuous data acquires birthday-pair ties at large N
    # (~2% of samples at N=3e6); pairs are harmless and must not warn, while
    # genuinely quantised data (few-level column) still must
    E = gmm_mi_torch.estimator
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3_000_000, 1, dtype=torch.float64, generator=g)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        E._rank_gaussianise(x.to(torch.float32))   # pairs only: silent
    q = torch.randint(0, 5, (10_000, 1), generator=g).double()
    with pytest.warns(RuntimeWarning, match='tied values'):
        E._rank_gaussianise(q)


def test_integer_input_and_dtype_validation():
    # integer input is promoted to float64 at entry (as_tensor would hand
    # the standardisation an int64 tensor, whose .std() raises); fp16/bf16
    # working dtypes are rejected up front (cholesky unsupported deep inside)
    rng = np.random.default_rng(0)
    Xi = rng.integers(0, 1000, size=(400, 2))
    m, s = estimate(Xi, 'MI', max_components=2, n_bootstrap=2,
                    mc_samples=1000)
    assert np.isfinite(m)
    with pytest.raises(ValueError, match='dtype'):
        estimate(Xi.astype(float), 'MI', dtype=torch.float16,
                 max_components=2)


def _scaled_pair(scale, rho=0.8, N=600, seed=0):
    rng = np.random.default_rng(seed)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    return rng.multivariate_normal([0, 0], cov, N) * scale


def test_return_fit_tiny_scale_units():
    # FittedGMM factorised the ORIGINAL-units covariance, so
    # columns with std ~1e-21 (strain-scale data) tripped the absolute
    # dead test and silently returned identity covariances. The repair now
    # happens in standardised units and the back-transform runs at float64.
    X = _scaled_pair(1e-21)
    _, _, fit = estimate(X, 'MI', n_bootstrap=0, fixed_components_number=1,
                         return_fit=True)
    assert np.allclose(fit.covariances_[0], np.cov(X.T), rtol=0.2)
    s = fit.score_samples(X[:50])
    assert np.isfinite(s).all() and s.std() > 0
    S = fit.sample(10_000, seed=1)
    assert abs(float(np.log10(S.std(0)).mean()) + 21.0) < 0.5


def test_return_fit_mixed_scale_repair():
    # with reg_covar below float32 resolution and a near-collinear pair at
    # scales (1e-4, 1), a repair at FittedGMM construction used to add
    # 1e-6 x the LARGEST original-unit variance to every diagonal entry,
    # inflating the small column's variance ~100x; repaired in standardised
    # units, the small column keeps its true ~1e-8 variance
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 2000)
    y = x + 1e-5 * rng.normal(size=2000)
    X = np.column_stack([x * 1e-4, y])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        _, _, fit = estimate(X, 'MI', n_bootstrap=0,
                             fixed_components_number=1, return_fit=True,
                             dtype=torch.float32, reg_covar=1e-9)
    assert fit.covariances_[0][0, 0] < 5e-8


def test_return_fit_huge_scale_fp32():
    # float32 data at |x| ~ 1e20: the old working-dtype back-transform
    # overflowed to inf and the fit came back as identity covariances under
    # a generic non-finite warning; the float64 back-transform keeps the
    # true ~1e40 covariances
    X = _scaled_pair(1e20, rho=0.9)
    _, _, fit = estimate(X, 'MI', n_bootstrap=0, fixed_components_number=1,
                         return_fit=True, dtype=torch.float32)
    assert np.isfinite(fit.covariances_).all()
    assert fit.covariances_[0][0, 0] > 1e38


def test_mc_chunk_bitwise_invariance():
    # the MC sample stream used to be sliced per replicate
    # chunk, and mc_chunk='auto' is sized from free device memory at call
    # time, so a fixed seed did not reproduce on a busy GPU. Replicates now
    # draw from their own seeded streams: results are independent of
    # mc_chunk (bitwise on CPU; on CUDA the integrand's batched reductions
    # keep same-seed agreement at fp noise).
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], [[1, .6], [.6, 1]], 3000)
    common = dict(protocol='batched', max_components=2, n_bootstrap=8,
                  mc_samples=5000, seed=3, em_chunk=8)
    ref = estimate(X, 'MI', mc_chunk=8, **common)
    for c in (1, 3, 'auto'):
        out = estimate(X, 'MI', mc_chunk=c, **common)
        if os.environ.get('GMM_MI_DEVICE', 'cpu') == 'cpu':
            assert out == ref, c
        else:
            assert abs(out[0] - ref[0]) < 1e-4, c
            assert abs(out[1] - ref[1]) < 1e-4, c


def test_mc_oom_retry_stream_invariant(monkeypatch):
    # an out-of-memory retry inside the MC stage used to re-draw a different
    # sample stream; with per-replicate generators the retried run must
    # return exactly the uncontended result
    E = gmm_mi_torch.estimator
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], [[1, .6], [.6, 1]], 2000)
    common = dict(max_components=2, n_bootstrap=8, mc_samples=4000, seed=1,
                  em_chunk=8, mc_chunk=8, device='cpu', dtype=torch.float64)
    ref = estimate(X, 'MI', **common)
    state = {'failed': False}
    orig = E.gmm_score

    def flaky(pts, w, mu, chol):
        if not state['failed'] and pts.shape[0] > 2:
            state['failed'] = True
            raise torch.cuda.OutOfMemoryError('synthetic')
        return orig(pts, w, mu, chol)

    _patch_everywhere(monkeypatch, 'gmm_score', flaky)
    with pytest.warns(RuntimeWarning, match='retrying'):
        out = estimate(X, 'MI', **common)
    assert out == ref


def test_seed_and_bootstrap_bounds():
    # the per-replicate stream offsets require |seed| <= 2**62 and
    # n_bootstrap <= the category stride; both are rejected at entry
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], np.eye(2), 100)
    with pytest.raises(ValueError, match='seed'):
        estimate(X, 'MI', seed=1 << 63, max_components=2)
    with pytest.raises(ValueError, match='n_bootstrap'):
        estimate(X, 'MI', n_bootstrap=(1 << 20) + 1, max_components=2)


def test_autocast_suspended_inside_pin():
    # an ambient torch.autocast region used to run the cancellation-critical
    # float32 GEMMs at bf16 (shifting both the estimate and the selected k);
    # the precision pin now suspends autocast, so inside == outside bitwise
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], [[1, .6], [.6, 1]], 2000)
    common = dict(max_components=3, n_bootstrap=4, mc_samples=5000,
                  dtype=torch.float32, device='cpu', return_k=True)
    ref = estimate(X, 'MI', **common)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out = estimate(X, 'MI', **common)
    assert out == ref


def test_max_iter_exhaustion_warns():
    # EM used to exhaust max_iter silently (the sklearn-based reference
    # emits a ConvergenceWarning); em_fit now warns once per call with the
    # straggler count, and a converged fit stays silent
    E = gmm_mi_torch.estimator
    torch.manual_seed(0)
    X = torch.randn(400, 2, dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    w0, mu0, cov0 = em._init_params(X, 3, 4, 1e-6, generator=g)
    s = torch.ones(4, 400, dtype=torch.float64)
    with pytest.warns(RuntimeWarning, match='did not converge'):
        E.em_fit(X, s, w0, mu0, cov0, max_iter=1)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        E.em_fit(X, s, w0, mu0, cov0, max_iter=500)


def test_cv_masks_survive_default_device():
    # torch.set_default_device('cuda') used to break _cv_masks (CPU
    # generator vs default-device factories); the factories are pinned
    if not torch.cuda.is_available():
        pytest.skip('needs a CUDA device to change the default to')
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], [[1, .6], [.6, 1]], 500)
    Xt = X.copy()
    Xt[:100, 0] = 0.0          # a tied block, so the random tie-break runs
    try:
        torch.set_default_device('cuda')
        m, s = estimate(X, 'MI', max_components=2, n_bootstrap=2,
                        mc_samples=1000, device='cuda', dtype=torch.float32)
        # the default tie_rank='random' path used to
        # raise under a CUDA default device (CPU generator vs default-device
        # randperm — the same class as the _cv_masks fix)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            m2, s2 = estimate(Xt, 'MI', preprocess='gaussianise',
                              max_components=2, n_bootstrap=2,
                              mc_samples=1000, device='cuda',
                              dtype=torch.float32)
        # the AIC/BIC branch held the one unpinned
        # factory left in the module; with a CUDA default device and a
        # CPU fit it indexed a CPU tensor with a CUDA arange, after the
        # whole CV EM had been spent
        for mm in ('aic', 'bic'):
            m3, s3 = estimate(X, 'MI', max_components=2, n_bootstrap=2,
                              mc_samples=1000, device='cpu',
                              metric_method=mm)
            assert np.isfinite(m3)
    finally:
        torch.set_default_device(None)
    assert np.isfinite(m) and np.isfinite(m2)


def test_plotting_one_sigma_contour_constant():
    # the 1-sigma ellipse constant was chi2_2.ppf(0.32) = 0.77 (an inverted
    # quantile enclosing 32% of the mass); it must be the 68.27% quantile
    from gmm_mi_torch import plotting
    from scipy.stats import chi2
    r1, r2, r3 = plotting.find_contours([1, 2, 3])
    assert abs(r1 - np.sqrt(chi2.ppf(0.6827, 2))) < 1e-3
    assert abs(r2 - np.sqrt(chi2.ppf(0.95, 2))) < 1e-3
    assert abs(r3 - np.sqrt(chi2.ppf(0.995, 2))) < 1e-2


def _zero_inflated_pair(seed, N=6000, frac=0.3, rho=0.8):
    rng = np.random.default_rng(seed)
    z = rng.random(N) < frac
    g = rng.multivariate_normal([8, 8], [[1, rho], [rho, 1]], N)
    return np.where(z[:, None], 0.0, g)


def test_reroute_zero_inflated_fp32():
    # the GEMM kernels' uncentred origin moments leave a
    # rounding residue ~ u*P*|x|^2 that swamps a reg_covar-floored spike at
    # float32 — MI biased up to +60% (1.54 vs 0.96 at seed 2) with only
    # generic repair warnings. The detector must reroute such replicates to
    # the centred kernels: float32 now tracks float64, and the reroute
    # announces itself.
    E = gmm_mi_torch.estimator
    kw = dict(n_bootstrap=10, fixed_components_number=2, mc_samples=20_000)
    for seed in (0, 2):
        X = _zero_inflated_pair(seed)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            m64, s64 = estimate(X, 'MI', dtype=torch.float64, seed=seed, **kw)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter('always')
            m32, s32 = estimate(X, 'MI', dtype=torch.float32, seed=seed, **kw)
        assert abs(m32 - m64) <= 3 * (s32 ** 2 + s64 ** 2) ** 0.5 + 0.01, seed
        if constants._EM_KERNEL == 'gemm':
            assert any('legacy kernels' in str(r.message) for r in rec), seed


def test_reroute_matches_legacy_fp32(monkeypatch):
    # on the tripped class, float32 GEMM (with the reroute) and float32
    # legacy must agree within the combined bootstrap error: the
    # parity statement for the rerouted regime
    E = gmm_mi_torch.estimator
    X = _zero_inflated_pair(2)
    kw = dict(n_bootstrap=10, fixed_components_number=2, seed=2,
              mc_samples=20_000, dtype=torch.float32)
    # the kernel switch took effect (see test_gemm_legacy_estimate_parity_fp64)
    feature_calls = []
    orig_features = em._features

    def spy_features(X):
        feature_calls.append(1)
        return orig_features(X)
    _patch_everywhere(monkeypatch, '_features', spy_features)
    out, n_features = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for kernel in ('gemm', 'legacy'):
            _patch_everywhere(monkeypatch, '_EM_KERNEL', kernel)
            feature_calls.clear()
            out[kernel] = estimate(X, 'MI', **kw)
            n_features[kernel] = len(feature_calls)
    assert n_features['gemm'] > 0 and n_features['legacy'] == 0, n_features
    (mg, sg), (ml, sl) = out['gemm'], out['legacy']
    assert abs(mg - ml) <= 3 * (sg ** 2 + sl ** 2) ** 0.5 + 0.01


def test_reroute_leaves_safe_classes_alone():
    # the detector's two pinned negative cases: plain continuous data (must
    # stay entirely on the fast path) and near-collinear standardised data —
    # the detector's DELIBERATE blind spot, where float32 GEMM is accurate
    # and the legacy float32 kernel is the demonstrably worse target. A
    # future 'improvement' of the statistic must not silently reroute them.
    rng = np.random.default_rng(0)
    Xg = rng.multivariate_normal([0, 0], [[1, .6], [.6, 1]], 4000)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        estimate(Xg, 'MI', dtype=torch.float32, max_components=3,
                 n_bootstrap=5, mc_samples=5000)
    assert not any('legacy kernels' in str(r.message) for r in rec)
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 5000)
    Xc = np.column_stack([x, x + rng.normal(0, 1e-3, 5000)])
    kw = dict(fixed_components_number=2, n_bootstrap=8, mc_samples=10_000)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        m32, s32 = estimate(Xc, 'MI', dtype=torch.float32, **kw)
    assert not any('legacy kernels' in str(r.message) for r in rec)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        m64, s64 = estimate(Xc, 'MI', dtype=torch.float64, **kw)
    assert abs(m32 - m64) <= 3 * (s32 ** 2 + s64 ** 2) ** 0.5 + 0.05
    # line-collapsed subsets (y = x exactly on 20% of rows), at the origin
    # and displaced: the other shape the detector deliberately does not flag
    rng = np.random.default_rng(2)
    base = rng.multivariate_normal([0, 0], [[1, .5], [.5, 1]], 4000)
    mask = rng.random(4000) < 0.2
    base[mask, 1] = base[mask, 0]
    for off in (0.0, 3.0):
        Xl = base + off
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter('always')
            l32, t32 = estimate(Xl, 'MI', dtype=torch.float32, **kw)
        assert not any('legacy kernels' in str(r.message) for r in rec), off
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            l64, t64 = estimate(Xl, 'MI', dtype=torch.float64, **kw)
        assert abs(l32 - l64) <= 3 * (t32 ** 2 + t64 ** 2) ** 0.5 + 0.05, off


def test_reroute_never_fires_at_fp64(monkeypatch):
    # the float64 guarantee: on multimodal data at a sane
    # reg_covar, the detector must never trip at float64
    E = gmm_mi_torch.estimator
    trips = []
    orig = em._reroute_trips

    def spy(w, mu, cov, repaired=None):
        out = orig(w, mu, cov, repaired=repaired)
        trips.append(int(out.sum()))
        return out

    _patch_everywhere(monkeypatch, '_reroute_trips', spy)
    X = _three_component_data(N=6000)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        estimate(X, 'MI', protocol='batched', max_components=6,
                 n_bootstrap=5, mc_samples=5000, dtype=torch.float64)
    # the spy ran: the GEMM kernels consult the detector before every
    # E-step (the legacy kernels never do, so there it stays empty)
    assert trips or constants._EM_KERNEL == 'legacy'
    assert sum(trips) == 0


def test_reroute_fp64_tiny_regcovar():
    # at float64 the same residue defeats reg_covar <= ~1e-13: duplicated
    # points at reg_covar=1e-15 used to break kernel parity (GEMM ~1.0 vs
    # the analytic 0.7324). The reroute hands those replicates to the
    # centred kernels at float64 too.
    rng = np.random.default_rng(0)
    base = rng.multivariate_normal([0, 0], [[1, .5], [.5, 1]], 400)
    dup = np.repeat(
        rng.multivariate_normal([4, 4], [[.01, 0], [0, .01]], 1), 200, axis=0)
    X = np.vstack([base, dup])
    analytic = 0.7324          # H(1/3,2/3) + (2/3) * (-0.5 ln 0.75)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        m, s = estimate(X, 'MI', n_bootstrap=5, fixed_components_number=2,
                        reg_covar=1e-15, dtype=torch.float64,
                        mc_samples=20_000)
    assert abs(m - analytic) <= 3 * max(s, 0.03) + 0.05


def test_categorical_zero_inflated_fp32():
    # the same danger class reaches estimate_categorical through its 1-D
    # per-category fits (a zero spike at a nonzero standardised position);
    # the shared pipeline must give float32 the float64 answer
    rng = np.random.default_rng(5)
    N = 6000
    Y = rng.integers(0, 2, N)
    X = np.where(rng.random(N) < 0.4, 0.0, rng.normal(2.0 * Y, 1.0))
    kw = dict(max_components=3, n_bootstrap=8, mc_samples=10_000, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        m32, s32 = estimate_categorical(X, Y, dtype=torch.float32, **kw)
        m64, s64 = estimate_categorical(X, Y, dtype=torch.float64, **kw)
    assert abs(m32 - m64) <= 3 * (s32 ** 2 + s64 ** 2) ** 0.5 + 0.02


def test_gaussianise_random_ties_zero_inflated():
    # the v0.3.0 average-rank convention mapped a zero atom to a probit
    # point with a hole around it, fabricating ~0.24 nats between
    # INDEPENDENT 50%-zero-inflated columns; seeded random tie-ranks (the
    # new default) restore ~0, deterministically under the seed, while the
    # 'average' option reproduces the atom artefact
    rng = np.random.default_rng(0)
    N = 4000
    a = rng.normal(size=N)
    a[rng.random(N) < 0.5] = 0.0
    b = rng.normal(size=N)
    b[rng.random(N) < 0.5] = 0.0
    X = np.column_stack([a, b])
    kw = dict(max_components=5, n_bootstrap=5, mc_samples=20_000,
              return_k=True)
    with pytest.warns(RuntimeWarning, match='tied values'):
        m_r, s_r, k_r = estimate(X, 'MI', preprocess='gaussianise', **kw)
    assert abs(m_r) < 0.02 and k_r <= 2
    with pytest.warns(RuntimeWarning, match='tied values'):
        rerun = estimate(X, 'MI', preprocess='gaussianise', **kw)
    assert rerun == (m_r, s_r, k_r)
    with pytest.warns(RuntimeWarning, match='tied values'):
        m_a, _, _ = estimate(X, 'MI', preprocess='gaussianise',
                             tie_rank='average', **kw)
    assert m_a > 0.05
    with pytest.raises(ValueError, match='tie_rank'):
        estimate(X, 'MI', tie_rank='jitter', max_components=2)


def test_gaussianise_dependent_atoms_guidance():
    # when the zeros are SHARED between the columns, the randomised
    # transform is biased low while preprocess='none' stays near the truth
    # H(1/2) + 0.5 * I_gauss — the measured basis of the tie warning's
    # recommendation to prefer 'none' on heavily tied data
    rng = np.random.default_rng(3)
    N = 4000
    z = rng.random(N) < 0.5
    g = rng.multivariate_normal([0, 0], [[1, .8], [.8, 1]], N)
    X = np.where(z[:, None], 0.0, g)
    truth = np.log(2) + 0.5 * (-0.5 * np.log(1 - 0.8 ** 2))
    kw = dict(max_components=5, n_bootstrap=5, mc_samples=20_000)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        m_none, _ = estimate(X, 'MI', **kw)
        m_rand, _ = estimate(X, 'MI', preprocess='gaussianise', **kw)
    assert abs(m_none - truth) < abs(m_rand - truth)
    assert m_rand < truth - 0.05


def test_gaussianise_random_rank_properties():
    # within a tied block the random ranks are exactly the block's rank
    # range (in the seeded permutation's order, which needs the STABLE
    # argsort); untied data is bitwise identical to the average convention
    from scipy.stats import norm
    E = gmm_mi_torch.estimator
    x = torch.tensor([[3.0], [1.0], [2.0], [1.0], [3.0], [3.0], [0.5],
                      [1.0]], dtype=torch.float64)
    out = E._rank_gaussianise(x, tie_rank='random',
                              generator=torch.Generator().manual_seed(7))
    ranks = np.rint(norm.cdf(out[:, 0].numpy()) * (len(x) + 1)).astype(int)
    assert sorted(ranks[[1, 3, 7]].tolist()) == [2, 3, 4]   # the 1.0 block
    assert sorted(ranks[[0, 4, 5]].tolist()) == [6, 7, 8]   # the 3.0 block
    assert ranks[6] == 1 and ranks[2] == 5                  # untied exact
    g = torch.Generator().manual_seed(1)
    y = torch.randn(500, 1, dtype=torch.float64, generator=g)
    a = E._rank_gaussianise(y, tie_rank='random',
                            generator=torch.Generator().manual_seed(0))
    assert torch.equal(a, E._rank_gaussianise(y))


def test_gaussianise_ties_average_rank_regression():
    # positional (double-argsort) tie-breaking mapped a tied
    # block to a monotone probit ramp in row order, fabricating MI whenever
    # row order correlates with another variable. The worst case — a sorted
    # variable next to a constant column — used to return ~1.06 nats; with
    # average ranks the constant column carries no information and the MI
    # must be consistent with zero. The heavy ties must also warn.
    rng = np.random.default_rng(0)
    X = np.column_stack([np.sort(rng.normal(size=4000)), np.zeros(4000)])
    with pytest.warns(RuntimeWarning, match='tied values'):
        mi_mean, mi_std = estimate(X, 'MI', preprocess='gaussianise',
                                   max_components=3, n_bootstrap=10)
    assert abs(mi_mean) < 0.05


def test_gaussianise_matches_scipy_average_rankdata():
    # the rank-probit transform must follow scipy's 'average' rankdata
    # convention, computed at float64, on data with and without ties
    from scipy.stats import norm, rankdata
    E = gmm_mi_torch.estimator
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.integers(0, 5, 300).astype(float),
                         rng.normal(size=300)])
    with pytest.warns(RuntimeWarning, match='tied values'):
        out = E._rank_gaussianise(torch.as_tensor(X, dtype=torch.float64))
    ref = norm.ppf(np.column_stack(
        [rankdata(X[:, j], method='average') for j in range(2)])
        / (X.shape[0] + 1))
    assert np.allclose(out.cpu().numpy(), ref, atol=1e-12)


def test_return_fit_gaussianise_warns_probit_space():
    # return_fit with gaussianise cannot be returned in original units (the
    # rank transform has no parametric inverse): it must warn, and the model
    # it returns lives in rank-probit space (means ~0, not the data's ~100)
    rho = 0.6
    cov = np.array([[1.0, rho], [rho, 1.0]])
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([100.0, 100.0], cov, 4000)
    with pytest.warns(RuntimeWarning, match='gaussianise'):
        _, _, fit = estimate(X, 'MI', preprocess='gaussianise',
                             max_components=3, n_bootstrap=5,
                             return_fit=True)
    mean_fit = (fit.weights_[:, None] * fit.means_).sum(0)
    assert np.all(np.abs(mean_fit) < 1.0)


def test_spike_pair_fp32_end_to_end():
    # beta-test regression: a pair of zero-inflated variables at float32 with
    # the tester's settings used to abort ("covariance factorisation failed
    # even after diagonal regularisation"). Needs the full-strength
    # configuration to trip, so it is skipped on plain CPU runs where it is
    # slow; the mechanisms are unit-tested above.
    if os.environ.get('GMM_MI_DEVICE') != 'cuda' and \
            not os.environ.get('GMM_MI_OFFLINE'):
        pytest.skip('full-strength run; covered on CUDA and offline suites')
    rng = np.random.default_rng(0)

    def zi(p, scale=0.1, N=5000):
        return np.where(rng.random(N) < p, 0.0,
                        np.abs(rng.normal(0, scale, N)))

    zi(0.8)
    rng.normal(0, 1, 5000)              # matches the failing realisation
    X = np.column_stack([zi(0.8), zi(0.7)])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        m, s = estimate(X, 'MI', dtype=torch.float32, n_bootstrap=20,
                        max_components=20, n_inits=5, n_folds=3,
                        mc_samples=10_000)
    assert np.isfinite(m) and np.isfinite(s)


def test_init_draw_chunk_invariant():
    # the default init draws its (R,N,K) responsibilities
    # per replicate chunk, each replicate from its own generator seeded off
    # the caller's stream, so the init (and everything downstream) is
    # independent of em_chunk and of the OOM halve-and-retry by
    # construction — on CUDA too, where chunked draws from ONE Philox
    # generator would differ with the chunking
    E = gmm_mi_torch.estimator
    orig = em._m_step
    devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    for dev in devices:
        X = torch.randn(600, 2, generator=torch.Generator().manual_seed(0),
                        dtype=torch.float64).to(dev)
        ak = torch.arange(1, 4, device=dev).repeat_interleave(4)   # R=12
        outs, draws = [], []
        for chunk in (12, 5, 1):
            seen = []

            def spy(Xr, resp, s, reg, seen=seen):
                seen.append(resp.clone())
                return orig(Xr, resp, s, reg)
            _set_everywhere('_m_step', spy)
            try:
                g = torch.Generator(device=dev).manual_seed(11)
                outs.append(em._init_params(X, 3, 12, 1e-6, generator=g,
                                            active_k=ak, em_chunk=chunk))
            finally:
                _set_everywhere('_m_step', orig)
            draws.append(torch.cat(seen))
        for dr, o in zip(draws[1:], outs[1:]):
            # the normalised draw is bitwise chunk-invariant everywhere; the
            # M-step's reduction order depends on the batch on CUDA (as
            # documented for em_chunk), so the parameters are compared at
            # float64 roundoff there
            assert torch.equal(draws[0], dr), dev
            for a, b in zip(outs[0], o):
                if dev == 'cpu':
                    assert torch.equal(a, b)
                else:
                    assert torch.allclose(a, b, rtol=1e-12, atol=1e-12)
        # dead padding stays exact identity / zero
        w, mu, cov = outs[0]
        assert torch.equal(w[0, 1:], torch.zeros_like(w[0, 1:]))
        assert torch.equal(cov[0, 1], torch.eye(2, dtype=cov.dtype,
                                                 device=dev))


def test_init_draw_is_chunked_on_device():
    # the responsibility draw used to be one (R,N,K) allocation plus two
    # full-size transients regardless of em_chunk; now the peak scales with
    # the chunk (measured on the GB10: 2.14x -> 1.26x the draw at
    # em_chunk=R/8, the remainder being the per-chunk init M-step)
    if not torch.cuda.is_available():
        pytest.skip('peak-memory measurement needs a CUDA device')
    E = gmm_mi_torch.estimator
    R, N, K = 64, 20000, 8
    X = torch.randn(N, 2, device='cuda', dtype=torch.float32)
    g = torch.Generator(device='cuda').manual_seed(0)
    em._init_params(X, K, 8, 1e-6, generator=g, em_chunk=8)   # warm-up
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    em._init_params(X, K, R, 1e-6, generator=g, em_chunk=8)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    draw = R * N * K * 4
    # what remains is the per-chunk legacy init M-step ((4d+4) units per
    # chunk replicate = 1.25x at d=2 and an R/8 chunk); v0.4.0 measured
    # 2.14x here because it held the full draw plus one transient
    assert peak < 1.6 * draw, peak / draw


def test_cv_masks_are_expand_views(monkeypatch):
    # select_batched used to repeat the (I*F, N) CV masks
    # max_components times as dense working-dtype copies (finding 12:
    # 2(K+1)*I*F*N*itemsize un-chunked; 40 GiB of the N=1e8 peak in
    # docs/performance_notes.md).
    # The masks are now (K, I, F, N) expand() views of one (F, N) pair, and
    # em_fit/val_ll gather each chunk's rows — same values, no copies.
    E = gmm_mi_torch.estimator
    N, F, I, K = 5000, 2, 3, 4
    seen = []
    orig_em, orig_vl = E.em_fit, E.val_ll

    def spy_em(X, s, *a, **k):
        seen.append(s)
        return orig_em(X, s, *a, **k)

    def spy_vl(X, s, *a, **k):
        seen.append(s)
        return orig_vl(X, s, *a, **k)
    _patch_everywhere(monkeypatch, 'em_fit', spy_em)
    _patch_everywhere(monkeypatch, 'val_ll', spy_vl)
    X = torch.randn(N, 2, dtype=torch.float64,
                    generator=torch.Generator().manual_seed(0))
    E.select_batched(X, max_components=K, n_folds=F, n_inits=I,
                     init_type='minmax', em_chunk=5, max_iter=3)
    assert len(seen) >= 2
    for s in seen[:2]:
        assert s.shape == (K, I, F, N)
        assert s.untyped_storage().nbytes() == F * N * 8     # one (F,N) base
    # the gather reproduces the materialised rows for every chunk cut
    s = seen[0]
    dense = s.reshape(-1, N)
    for sl in (slice(0, 5), slice(5, 10), slice(20, 25), slice(22, 40)):
        assert torch.equal(chunking._rows(s, sl), dense[sl])
    # and the kernels give bitwise the same answer on the view and the copy
    g = torch.Generator().manual_seed(1)
    w0, mu0, cov0 = em._init_params(X, 2, K * I * F, 1e-6, generator=g,
                                    init_type='minmax')
    ov = E.em_fit(X, s, w0, mu0, cov0, em_chunk=7, max_iter=5)
    od = E.em_fit(X, dense, w0, mu0, cov0, em_chunk=7, max_iter=5)
    for a, b in zip(ov, od):
        assert torch.equal(a, b)
    assert torch.equal(E.val_ll(X, s, *ov[:3], em_chunk=7),
                       E.val_ll(X, dense, *od[:3], em_chunk=7))


def _moment_cases():
    # (R, N, K, d): R != K both ways with a tail, block-exact at q=2,
    # tail-only (nb=0), K=1 (the reshape is a view there) and R=1
    return [(3, 1300, 5, 2), (5, 1300, 3, 2), (5, 512, 3, 1), (4, 300, 2, 2),
            (16, 4000, 1, 3), (1, 4000, 6, 3)]


def _moment_inputs(R, N, K, d, dtype, device):
    g = torch.Generator().manual_seed(R * 1000 + N + K)
    X = torch.randn(N, d, dtype=dtype, generator=g).to(device)
    # asymmetric in (r, k) so a swapped index cannot hide
    scale = (10 * torch.arange(R).view(R, 1, 1) + torch.arange(K).view(1, 1, K)
             + 1).to(dtype)
    wr = (torch.rand(R, N, K, dtype=dtype, generator=g) + 0.5) * scale
    return wr.to(device), em._features(X)


def test_moment_gemm_float32_block_bound():
    # the block-batched float32
    # _moment_gemm against a float64 einsum of the SAME float32 inputs,
    # elementwise inside the order-independent bound
    # block * 2^-24 * (|wr|^T |F|) (observed error is ~2% of it); and the
    # float64 branch against the einsum at 1e-13 relative
    E = gmm_mi_torch.estimator
    devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    for dev in devices:
        for R, N, K, d in _moment_cases():
            wr, F = _moment_inputs(R, N, K, d, torch.float32, dev)
            ref = torch.einsum('rnk,nq->rkq', wr.double(), F.double())
            bound = (constants._MSTEP_BLOCK * 2.0 ** -24
                     * torch.einsum('rnk,nq->rkq', wr.abs().double(),
                                    F.abs().double()) + 1e-12 * ref.abs())
            with precision._pinned_precision():
                S = em._moment_gemm(wr, F)
            assert S.dtype == torch.float64 and S.shape == (R, K, d + d * (d + 1) // 2)
            assert ((S - ref).abs() <= bound).all(), (dev, R, N, K, d)
            wr64, F64 = _moment_inputs(R, N, K, d, torch.float64, dev)
            ref64 = torch.einsum('rnk,nq->rkq', wr64, F64)
            with precision._pinned_precision():
                S64 = em._moment_gemm(wr64, F64)
            assert ((S64 - ref64).abs() <= 1e-13 * ref64.abs().max()).all()


def test_moment_gemm_peak_on_device():
    # the M-step moment GEMM may hold one copy of wr plus
    # the block outputs (theory 1 + 3q/b = 1.26 units at d=8, observed
    # 1.26-1.45 with allocator rounding); a second copy would read >= 2.26,
    # the old R-fold broadcast of F 22-23. Warm up first: the first call
    # in a process lands the cuBLAS workspace in max_memory_allocated.
    if not torch.cuda.is_available():
        pytest.skip('peak-memory measurement needs a CUDA device')
    E = gmm_mi_torch.estimator
    R, K, d = 16, 2, 8
    for N in (65536, 65636):          # block-exact, and with a tail
        wr, F = _moment_inputs(R, N, K, d, torch.float32, 'cuda')
        with precision._pinned_precision():
            em._moment_gemm(wr, F)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            em._moment_gemm(wr, F)
            torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        assert peak <= 1.75 * R * N * K * 4, (N, peak / (R * N * K * 4))


def test_byte_models_and_fixed_cost(monkeypatch):
    # the auto-chunk models re-derived on the GB10
    # (validation/bench_mem_models.py). Unit-level pins on their shape;
    # the measured-peak comparison itself is the bench script's job.
    E = gmm_mi_torch.estimator
    f32 = torch.float32
    em = [chunking._em_bytes_per_replicate(1000, K, 2, f32) for K in (1, 2, 3, 20)]
    assert all(b > a for a, b in zip(em, em[1:]))
    if constants._EM_KERNEL == 'gemm':
        # small K is dominated by the (R,N) temporaries, not by 3K
        assert chunking._em_bytes_per_replicate(1000, 1, 2, f32) >= 1000 * 4 * 7
        assert chunking._em_bytes_per_replicate(1000, 1, 2, f32) < 1000 * 4 * 9
        assert chunking._em_fixed_bytes(1000, 8, f32) == 2 * 1000 * 44 * 4
        assert chunking._em_fixed_bytes(1000, 8, f32, n_chunk=100) == 2 * 100 * 44 * 4
    else:
        assert chunking._em_fixed_bytes(1000, 8, f32) == 0
    # n_chunk caps the per-replicate term; the init stage ignores it and
    # carries the broadcast (4d+2)K legacy peak over the full N
    assert chunking._em_bytes_per_replicate(10**6, 3, 2, f32, n_chunk=1000) \
        == chunking._em_bytes_per_replicate(1000, 3, 2, f32)
    init = chunking._init_bytes_per_replicate(1000, 20, 8, f32,
                                              'random_responsibilities')
    assert init >= 1000 * 4 * (34 * 20)
    assert chunking._init_bytes_per_replicate(1000, 20, 8, f32, 'kmeans') == init
    assert chunking._init_bytes_per_replicate(1000, 20, 8, f32, 'minmax') \
        == chunking._em_bytes_per_replicate(1000, 20, 8, f32)
    # the MC model is bounded below by gmm_sample's (S,d,d) gather at K=1
    assert chunking._mc_bytes_per_replicate(1000, 1, 8, f32) >= 1000 * 4 * 98
    assert chunking._mc_bytes_per_replicate(1000, 20, 8, f32) >= 1000 * 4 * (25 * 20)
    # a stage's fixed allocation comes off the budget before the division.
    # Every query the sizing makes of the device is faked, so the numbers do
    # not depend on the machine: 2 GB free, nothing cached, no per-process
    # memory limit, and no CUDA device needed
    monkeypatch.setattr(torch.cuda, 'mem_get_info',
                        lambda dev=None: (2 * 10**9, 4 * 10**9))
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda dev=None: 0)
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda dev=None: 0)
    monkeypatch.setattr(torch.cuda, 'get_per_process_memory_fraction',
                        lambda dev=None: 1.0, raising=False)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    n0 = chunking._auto_chunk(1000, 10**7, 'cuda')
    n1 = chunking._auto_chunk(1000, 10**7, 'cuda', fixed_bytes=5 * 10**8)
    # half of the 2 GB at 10 MB per replicate, then 0.5 GB less
    assert (n0, n1) == (100, 50)
    assert chunking._resolve_chunk('auto', 1000, 10**7, 'cuda',
                                   fixed_bytes=5 * 10**8) == n1
    assert chunking._resolve_chunk(7, 1000, 10**7, 'cuda',
                                   fixed_bytes=10**12) == 7


def test_init_stage_sized_apart_from_em():
    # 'auto' sizes the init stage from its own model: at K=20, d=2 the init
    # peak per replicate is (4d+3)K+4 = 224 units against the EM step's
    # ~44, so under a tight (mocked) memory budget the init batch must be
    # smaller than the EM batch; an integer em_chunk is honoured by both
    E = gmm_mi_torch.estimator
    seen = {}
    orig_init, orig_em = em._init_params, E.em_fit

    def spy_init(*a, **k):
        seen['init'] = k['em_chunk']
        return orig_init(*a, **k)

    def spy_em(*a, **k):
        seen.setdefault('em', k['em_chunk'])
        return orig_em(*a, **k)
    saved = (em._init_params, E.em_fit, torch.cuda.mem_get_info)
    _set_everywhere('_init_params', spy_init)
    _set_everywhere('em_fit', spy_em)
    torch.cuda.mem_get_info = lambda dev=None: (10**9, 10**9)
    try:
        X = torch.randn(20000, 2, dtype=torch.float32)
        E._select_and_fit(
            X,
            dict(protocol='batched', fixed_components_number=None,
                 max_components=20, n_folds=2, n_inits=3,
                 metric_method='valid', threshold_components=1e-5,
                 patience=1),
            dict(reg_covar=1e-6, threshold_fit=1e-5, max_iter=2,
                 em_chunk='auto', n_chunk=None,
                 init_type='minmax', scale=None, seed=0))
        if torch.cuda.is_available():
            # only a CUDA device resolves 'auto' from the models (and
            # bypasses the floor at this budget); CPU returns 8 for both
            Xc = X.cuda()
            seen.clear()
            E._select_and_fit(
                Xc,
                dict(protocol='batched', fixed_components_number=None,
                     max_components=20, n_folds=2, n_inits=3,
                     metric_method='valid', threshold_components=1e-5,
                     patience=1),
                dict(reg_covar=1e-6, threshold_fit=1e-5, max_iter=2,
                     em_chunk='auto', n_chunk=None,
                     init_type='random_responsibilities', scale=None, seed=0))
            if constants._EM_KERNEL == 'gemm':
                assert seen['init'] < seen['em'], seen
            else:
                # the legacy EM model ((4d+4)K) is the larger one there, so
                # both land on the floor at this budget
                assert seen['init'] >= seen['em'], seen
        seen.clear()
        E._select_and_fit(
            X,
            dict(protocol='batched', fixed_components_number=None,
                 max_components=3, n_folds=2, n_inits=3,
                 metric_method='valid', threshold_components=1e-5,
                 patience=1),
            dict(reg_covar=1e-6, threshold_fit=1e-5, max_iter=2,
                 em_chunk=5, n_chunk=None,
                 init_type='minmax', scale=None, seed=0))
        assert seen == {'init': 5, 'em': 5}
    finally:
        _set_everywhere('_init_params', saved[0])
        _set_everywhere('em_fit', saved[1])
        torch.cuda.mem_get_info = saved[2]


def test_partition_rows_gathered_per_chunk_bitwise():
    # the rerouted/GEMM partition used to gather s[gi]/s[li] up front — an
    # (R,N) copy per partition per iteration, N/n_chunk units of the
    # streamed budget. The rows are now gathered per sample chunk; the
    # result must be bitwise the per-replicate (unpartitioned) answer at
    # every em_chunk and n_chunk, and identical to the up-front gather.
    E = gmm_mi_torch.estimator
    if constants._EM_KERNEL != 'gemm':
        pytest.skip('partition exists only under the GEMM kernels')
    g = torch.Generator().manual_seed(0)
    X = torch.randn(3000, 2, dtype=torch.float32, generator=g)
    X = (X - X.mean(0)) / X.std(0)
    w0, mu0, cov0 = em._init_params(X, 2, 6, 1e-6, generator=g,
                                    init_type='minmax')
    # collapse one component far from the origin in half the replicates
    mu0[::2, 0] = 4.0
    cov0[::2, 0] = 1e-6 * torch.eye(2)
    s = torch.rand(6, 3000, generator=g) + 0.5
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for n_chunk in (None, 700):
            ref = E.em_fit(X, s, w0, mu0, cov0, em_chunk=1, max_iter=6,
                           n_chunk=n_chunk)
            for em_chunk in (6, 2):
                out = E.em_fit(X, s, w0, mu0, cov0, em_chunk=em_chunk,
                               max_iter=6, n_chunk=n_chunk)
                for a, b in zip(ref, out):
                    assert torch.equal(a, b), (n_chunk, em_chunk)


def test_bootstrap_counts_stream_and_transients(monkeypatch):
    # the multinomial path's draw is the validated
    # resample stream and must be bitwise the (B,N)-matrix draw it replaces
    # (the probability row is expanded, the scatter source is a view); the
    # large-N path (N > 2^24) draws one replicate at a time from
    # per-replicate generators as float64 uniforms, floor(u N) (v0.7.0): no
    # (B,N) int64, and no (N,) randint — that was the 32-bit modulo draw
    E = gmm_mi_torch.estimator
    N, B = 3000, 5
    outs = {}
    for dt in (torch.float64, torch.float32):
        g = torch.Generator().manual_seed(7)
        got = E._bootstrap_counts(N, B, dt, 'cpu', g)
        g = torch.Generator().manual_seed(7)
        # the reference is the dense (B,N) FLOAT64 row (the row is
        # float64 whatever the working dtype, see the test below),
        # scattered the way v0.4.0 did
        idx = torch.multinomial(torch.full((B, N), 1.0 / N,
                                           dtype=torch.float64), N,
                                replacement=True, generator=g)
        ref = torch.zeros(B, N, dtype=dt).scatter_add_(
            1, idx, torch.ones(B, N, dtype=dt))
        assert torch.equal(got, ref)
        assert got.dtype == dt
        assert torch.equal(got.sum(1), torch.full((B,), float(N), dtype=dt))
        outs[dt] = got
    assert torch.equal(outs[torch.float32].double(), outs[torch.float64])
    ri_shapes, rand_calls = [], []
    orig_ri, orig_rand = torch.randint, torch.rand

    def spy_ri(*a, **k):
        out = orig_ri(*a, **k)
        ri_shapes.append(tuple(out.shape))
        return out

    def spy_rand(*a, **k):
        out = orig_rand(*a, **k)
        rand_calls.append((tuple(out.shape), out.dtype, out.device.type))
        return out
    monkeypatch.setattr(torch, 'randint', spy_ri)
    monkeypatch.setattr(torch, 'rand', spy_rand)
    _patch_everywhere(monkeypatch, '_MULTINOMIAL_MAX_CATEGORIES', 8)
    g = torch.Generator().manual_seed(7)
    got = E._bootstrap_counts(N, B, torch.float32, 'cpu', g)
    assert torch.equal(got.sum(1), torch.full((B,), float(N)))
    assert ri_shapes == [(B,)]                    # the seeds, and nothing else
    # one float64 row of uniforms per replicate, whatever the working dtype
    assert rand_calls == [((N,), torch.float64, 'cpu')] * B
    assert (got >= 0).all() and got.dtype == torch.float32


def test_large_n_bootstrap_draw_is_uniform(monkeypatch):
    # v0.7.0: the N > 2^24 path draws floor(u N) from float64 uniforms. The
    # torch.randint it replaced reduced a 32-bit draw modulo N, so the first
    # 2^32 mod N indices were drawn ceil(2^32/N)/floor(2^32/N) times as often
    # as the rest: at N=1e7 that is +0.233% on the first 49.7% of rows, 9-12
    # sigma at B=8 (measured on v0.6.1 over three seeds on both devices,
    # while the new draw sits within 2.2 sigma). At N=3e6 the old tilt is
    # 2.7 sigma and the two draws cannot be told apart, hence 1e7 (~1 s and
    # ~0.5 GB per device). One function, not parametrised, so the test
    # counts hold on CPU-only hosts.
    E = gmm_mi_torch.estimator
    _patch_everywhere(monkeypatch, '_MULTINOMIAL_MAX_CATEGORIES', 8)
    # the patch took effect: below the real cap only the multinomial path
    # calls torch.multinomial, and nothing else here does
    multinomial_calls = []
    orig_multinomial = torch.multinomial

    def spy_multinomial(*args, **kwargs):
        multinomial_calls.append(1)
        return orig_multinomial(*args, **kwargs)
    monkeypatch.setattr(torch, 'multinomial', spy_multinomial)
    N, B = 10_000_000, 8
    m = (1 << 32) % N
    se = math.sqrt(1 / (B * m) + 1 / (B * (N - m)))     # Poisson(1) counts
    for dev in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
        g = torch.Generator(device=dev).manual_seed(7)
        s = E._bootstrap_counts(N, B, torch.float32, dev, g)
        assert torch.equal(s.sum(1), torch.full((B,), float(N), device=dev))
        assert (s >= 0).all()
        ratio = s[:, :m].double().mean().item() / s[:, m:].double().mean().item()
        assert abs(ratio - 1) <= 4 * se, (dev, (ratio - 1) / se)
        del s
    assert multinomial_calls == []


def test_large_n_bootstrap_draw_mechanism(monkeypatch):
    # pins the map u -> floor(u N), clamped to N-1, independently of torch's
    # RNG: torch.rand is replaced by a fixed float64 vector. For every float64
    # u < 1 and N <= 2^53, floor(fl(u N)) <= N-1 (the deficit N 2^-53 is at
    # least half an ulp of N, with equality only at powers of two, where the
    # product is exact), so the clamp acts only on u == 1.0: a guard against
    # a kernel returning 1.0 (torch reflects it to 0.0 today), which would
    # otherwise raise in scatter_add_. CPU only: an out-of-range index on
    # CUDA is a device assert, not an exception. A .round() or .ceil() form
    # fails at u = 0.5 and at nextafter(1, 0); N=12 is the non-power-of-two
    # case, the only one where the product rounds at all (downwards).
    E = gmm_mi_torch.estimator
    _patch_everywhere(monkeypatch, '_MULTINOMIAL_MAX_CATEGORIES', 8)
    top = math.nextafter(1.0, 0.0)                      # 1 - 2^-53
    cases = {
        16: [0.0, 1.0, top, 0.5, 15 / 16, 1 / 16, 1 / 16 - 2.0 ** -56, 0.999],
        12: [top, 1 - 2.0 ** -52, 1.0, 0.5, 11 / 12, 0.0, 1 / 12, 0.25],
    }
    for N, us in cases.items():
        us = (us + [0.5 * (i + 1) / N for i in range(N)])[:N]   # pad to N
        u = torch.tensor(us, dtype=torch.float64)
        monkeypatch.setattr(torch, 'rand', lambda *a, u=u, **k: u.clone())
        got = E._bootstrap_counts(N, 1, torch.float32, 'cpu',
                                  torch.Generator().manual_seed(1))
        exp = torch.tensor([min(math.floor(x * N), N - 1) for x in us])
        assert exp[:3].tolist() == ([0, 15, 15] if N == 16 else [11, 11, 11])
        assert torch.equal(got[0], torch.bincount(exp, minlength=N).float())


def test_oom_retry_releases_after_handler(monkeypatch):
    # the OOM handler used to call empty_cache inside the except clause,
    # where the in-flight exception still referenced the failed attempt's
    # frame and tensors (a no-op); now it runs once the exception is cleared
    import sys
    E = gmm_mi_torch.estimator
    states = []
    monkeypatch.setattr(torch.cuda, 'empty_cache',
                        lambda: states.append(sys.exc_info()[0]))

    def fn(sl):
        if sl.stop - sl.start > 2:
            raise torch.cuda.OutOfMemoryError('synthetic')
        return torch.arange(sl.start, sl.stop)
    with pytest.warns(RuntimeWarning):
        out = torch.cat(chunking._run_chunked(8, 8, fn))
    assert torch.equal(out, torch.arange(8))
    assert states == [None, None]


def test_categorical_mc_peak_independent_of_categories():
    # the categorical MC stage stacked all C per-category scores into a
    # (C,b,S) tensor; it now accumulates a running logaddexp, so the peak
    # no longer scales with C (results differ at roundoff only; a CPU
    # comparison of the two forms was bitwise)
    if not torch.cuda.is_available():
        pytest.skip('peak-memory measurement needs a CUDA device')
    rng = np.random.default_rng(3)
    peaks = []
    for C in (3, 12):
        Y = rng.integers(0, C, 200 * C)
        X = rng.normal(1.0 * Y, 1.0)
        estimate_categorical(X, Y, max_components=1, n_bootstrap=4,
                             mc_samples=20_000, mc_chunk=4, device='cuda',
                             dtype=torch.float32)          # warm-up
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        m, s = estimate_categorical(X, Y, max_components=1, n_bootstrap=4,
                                    mc_samples=100_000, mc_chunk=4,
                                    device='cuda', dtype=torch.float32)
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() - base)
        assert np.isfinite(m)
    # a (C,b,S) stack would add (12-3)*4*1e5*4 = 14.4 MB between the two
    assert peaks[1] < peaks[0] + 4 * 10**6, peaks


def test_degenerate_sample_sizes_raise_or_warn():
    # N=2-3 used to pass the fold check and return MI of
    # ~5-6 nats without a word. Now: a training fold with fewer than d+1
    # samples cannot estimate a covariance -> ValueError at entry; below
    # 100 samples (per dataset / per category) a RuntimeWarning names the
    # finite-sample bias.
    rng = np.random.default_rng(0)
    E = gmm_mi_torch.estimator
    for N in (2, 3, 5):
        with pytest.raises(ValueError, match='smallest training fold'):
            estimate(rng.normal(size=(N, 2)), 'MI', max_components=2,
                     n_bootstrap=0, mc_samples=100)
    # exact arithmetic of the floor: N - ceil(N / n_folds) >= d + 1
    with pytest.raises(ValueError, match='smallest training fold'):
        selection._validate_folds(5, 2, d=2)          # 5 - 3 = 2 < 3
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        selection._validate_folds(200, 2, d=2)        # silent at N >= 100
    with pytest.warns(RuntimeWarning, match='finite-sample bias'):
        selection._validate_folds(6, 2, d=2)          # 6 - 3 = 3 >= 3: passes, warns
    with pytest.warns(RuntimeWarning, match='finite-sample bias'):
        m, s = estimate(rng.normal(size=(60, 2)), 'MI', max_components=2,
                        n_bootstrap=2, mc_samples=500)
    assert np.isfinite(m)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        estimate(rng.normal(size=(300, 2)), 'MI', max_components=2,
                 n_bootstrap=2, mc_samples=500)
    # categorical: per category, d=1 -> a category of 3 has a 1-sample
    # training fold
    Y = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    with pytest.raises(ValueError, match='smallest category'):
        estimate_categorical(rng.normal(size=12), Y, max_components=1,
                             n_bootstrap=0, mc_samples=100)


def test_device_argument_validated_at_entry():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    common = dict(max_components=2, n_bootstrap=2, mc_samples=500)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        m0, _ = estimate(X, 'MI', device='cpu', **common)
        m1, _ = estimate(X, 'MI', device=torch.device('cpu'), **common)
    assert m0 == m1
    with pytest.raises(ValueError, match='device must be'):
        estimate(X, 'MI', device='cuad', **common)
    with pytest.raises(ValueError, match='device'):
        estimate_categorical(X[:, 0], (X[:, 1] > 0).astype(int),
                             device='cuad', max_components=1,
                             n_bootstrap=0, mc_samples=100)
    n_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0
    with pytest.raises(ValueError, match='CUDA'):
        estimate(X, 'MI', device=f'cuda:{n_cuda + 5}', **common)
    if n_cuda:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            for dev in ('cuda', 'cuda:0', torch.device('cuda'),
                        torch.device('cuda', 0)):
                m, s = estimate(X, 'MI', device=dev, dtype=torch.float32,
                                **common)
                assert np.isfinite(m)


def test_fitted_gmm_score_samples_shapes():
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], [[1, .5], [.5, 1]], 500)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        m, s, fit = estimate(X, 'MI', max_components=2, n_bootstrap=2,
                             mc_samples=500, return_fit=True)
    pts = np.zeros((4, 2))
    assert fit.score_samples(pts).shape == (4,)
    one = fit.score_samples(np.array([0.1, 0.2]))        # one 2-D point
    assert one.shape == (1,)
    assert np.isclose(one[0], fit.score_samples(np.array([[0.1, 0.2]]))[0])
    with pytest.raises(ValueError, match=r'shape \(n, 2\)'):
        fit.score_samples(np.zeros((4, 3)))
    with pytest.raises(ValueError, match=r'shape \(n, 2\)'):
        fit.score_samples(np.zeros((2, 2, 2)))
    # a 1-D model takes a 1-D array as n points
    E = gmm_mi_torch.estimator
    g1 = E.FittedGMM(torch.tensor([1.0]), torch.zeros(1, 1), torch.ones(1, 1, 1))
    assert g1.score_samples(np.array([0.0, 1.0, 2.0])).shape == (3,)


def test_plotting_internals_hardened():
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    P = pytest.importorskip('gmm_mi_torch.plotting')
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], [[1, .9], [.9, 1]], 2000)
    # repeated mass levels used to raise 'Contour levels must be increasing'
    fig = P.plot_contours(X, X[::2], mass_levels=(0.5, 0.5, 0.9))
    plt.close(fig)
    # a coarse grid with a narrow ridge: thresholds above the grid maximum
    fig = P.plot_contours(X, X[::2], gridsize=8, mass_levels=(0.01, 0.68))
    plt.close(fig)
    # a constant column fails with a readable ValueError, not scipy's
    Xc = X.copy()
    Xc[:, 1] = 1.0
    with pytest.raises(ValueError, match='non-singular covariance'):
        P.plot_contours(Xc, Xc)
    # list input to the histogram helper
    fig, ax = plt.subplots()
    P.histogram_estimates([0.1, 0.2, 0.15], ax=ax)
    plt.close(fig)
    # the ellipse's weight marker is drawn once, not once per contour level
    fig, ax = plt.subplots()
    P.draw_ellipse(np.zeros(2), np.eye(2), 0.5, ax=ax, contour_levels=[1, 2, 3])
    assert len(ax.patches) == 3 and len(ax.collections) == 1
    plt.close(fig)
    est = np.column_stack([rng.normal(0.5, 0.05, 30), np.full(30, 0.05)])
    fig, ax = plt.subplots()
    biases, red_chi2, df = P.plot_bias_chi2_histogram(est.tolist(), 0.5, ax=ax)
    assert df == 29 and np.isfinite(red_chi2)
    plt.close(fig)


def test_bootstrap_resample_uniform_at_float32():
    # with the probability row at the working dtype,
    # torch's CPU multinomial accumulated a float32 CDF whose step 1/N
    # rounds differently in each binade of the running sum — regional
    # sampling weights 0.9896..1.0049 at N=1e6 (16 sigma), identical in
    # every replicate, a fixed bias on index-ordered data. The row is now
    # float64: regional weights within noise, and the float32 resample is
    # bitwise the float64 one on every device.
    E = gmm_mi_torch.estimator
    N, B = 1_000_000, 20
    devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    for dev in devices:
        s32 = E._bootstrap_counts(N, B, torch.float32, dev,
                                  torch.Generator(device=dev).manual_seed(10_000))
        s64 = E._bootstrap_counts(N, B, torch.float64, dev,
                                  torch.Generator(device=dev).manual_seed(10_000))
        assert torch.equal(s32.double(), s64), dev
        regional = s32.mean(0).view(8, -1).mean(1).cpu()
        sigma = (1.0 / (B * N / 8)) ** 0.5        # Poisson-ish, per region
        assert ((regional - 1.0).abs() / sigma).max() < 4.0, (dev, regional)


def test_precision_pin_preserves_knob_inheritance():
    # the pin recorded RESOLVED fp32_precision values
    # and wrote them back explicitly, so a child knob that inherited from
    # the generic setting left estimate() pinned and no longer followed
    # the caller's later generic change. The ruled test matrix: fresh
    # 'none' state, generic-only, explicit child != parent, intermediate
    # level explicit, nested pins.
    E = gmm_mi_torch.estimator
    if precision._FP32_KNOBS is None:
        pytest.skip('per-backend fp32_precision knobs need torch >= 2.9')
    C = torch._C
    levels = (('generic', 'all'), ('cuda', 'all'), ('cuda', 'matmul'),
              ('mkldnn', 'all'), ('mkldnn', 'matmul'))
    saved = [C._get_fp32_precision_getter(*lv) for lv in levels]

    def reset():
        for lv in levels:
            C._set_fp32_precision_setter(*lv, 'none')

    def cuda_mm():
        return torch.backends.cuda.matmul.fp32_precision

    def mk_mm():
        return torch.backends.mkldnn.matmul.fp32_precision
    try:
        # 0. fresh process: 'none' everywhere, restored as 'none'
        reset()
        with precision._pinned_precision():
            assert cuda_mm() == 'ieee' and mk_mm() == 'ieee'
        assert C._get_fp32_precision_getter('cuda', 'matmul') == 'none'
        assert C._get_fp32_precision_getter('generic', 'all') == 'none'
        # 1. generic only: children follow a later generic change
        reset()
        torch.backends.fp32_precision = 'tf32'
        with precision._pinned_precision():
            pass
        torch.backends.fp32_precision = 'ieee'
        assert cuda_mm() == 'ieee' and mk_mm() == 'ieee'
        # 2. explicit children differing from the parent stay explicit
        reset()
        torch.backends.fp32_precision = 'ieee'
        torch.backends.cuda.matmul.fp32_precision = 'tf32'
        torch.backends.mkldnn.matmul.fp32_precision = 'bf16'
        with precision._pinned_precision():
            pass
        assert cuda_mm() == 'tf32' and mk_mm() == 'bf16'
        torch.backends.fp32_precision = 'tf32'
        assert mk_mm() == 'bf16'
        # 3. an explicit intermediate level: untouched, and its inherited
        #    child keeps following it
        reset()
        C._set_fp32_precision_setter('cuda', 'all', 'tf32')
        with precision._pinned_precision():
            assert C._get_fp32_precision_getter('cuda', 'all') == 'tf32'
            assert cuda_mm() == 'ieee'
        assert cuda_mm() == 'tf32'
        C._set_fp32_precision_setter('cuda', 'all', 'ieee')
        assert cuda_mm() == 'ieee'
        # 4. nested pins under a generic-only setting
        reset()
        torch.backends.fp32_precision = 'tf32'
        with precision._pinned_precision():
            with precision._pinned_precision():
                assert cuda_mm() == 'ieee'
            assert cuda_mm() == 'ieee'
        assert cuda_mm() == 'tf32'
        torch.backends.fp32_precision = 'ieee'
        assert cuda_mm() == 'ieee' and mk_mm() == 'ieee'
    finally:
        for lv, v in zip(levels, saved):
            C._set_fp32_precision_setter(*lv, v)


def test_weight_chunks_accessor():
    # the streamed path reads weights through
    # _WeightChunks instead of materialising (R,N) copies. Pins: rows()
    # equals dense slicing for 2-D, 3-D and 4-D weights with and without a
    # row subset, is a view for 2-D weights, and totals() is the exact row
    # sum for the module's own (integer-valued) weights.
    E = gmm_mi_torch.estimator
    N = 1000
    base = (torch.rand(2, 3, N) > 0.5).double()            # (I=2, F=3, N)
    s4 = base.unsqueeze(0).expand(5, 2, 3, N)             # (K, I, F, N)
    dense = s4.reshape(-1, N)
    for s, R_all in ((s4, 30), (base, 6), (dense, 30)):
        for sl in (slice(0, R_all), slice(1, R_all - 1),
                   slice(R_all - 3, R_all + 5)):       # past the end: clipped
            wc = chunking._WeightChunks(s, sl, n_chunk=128)
            ref = s.reshape(-1, N)[sl]
            assert wc.shape == tuple(ref.shape)
            for i, n in ((0, 128), (128, 128), (896, 128), (0, N)):
                assert torch.equal(wc.rows(i, n), ref[:, i:i + n])
                rows = torch.tensor([0, wc.R - 1, 1][:wc.R])
                assert torch.equal(wc.rows(i, n, rows), ref[rows, i:i + n])
            assert torch.equal(wc.totals(), ref.sum(1).double())
            if s.dim() == 2:
                blk = wc.rows(128, 64)
                assert blk.data_ptr() == s[sl.start, 128:].data_ptr()  # a view
    # a dense tensor passed where an accessor is expected is wrapped
    wc = chunking._as_weight_chunks(dense[:4], 100)
    assert wc.shape == (4, N) and torch.equal(wc.rows(0, N), dense[:4])


def test_streamed_compaction_bitwise_with_nd_weights():
    # the streamed driver no longer compacts an (Ra,N) weight copy when
    # replicates converge; it indexes the accessor. With expand()-view CV
    # masks, replicates converging at different iterations, half the
    # replicates rerouted, em_fit and val_ll must be bitwise the same at
    # em_chunk=R, 3 and 1 and bitwise the dense-weight answer (CPU; both
    # kernels run this test on their legs)
    E = gmm_mi_torch.estimator
    g = torch.Generator().manual_seed(0)
    N = 2400
    X = torch.randn(N, 2, generator=g, dtype=torch.float64)
    X = (X - X.mean(0)) / X.std(0)
    train, val = selection._cv_masks(N, 2, 3, torch.float64)        # (3, 2, N)
    R = 6
    w0, mu0, cov0 = em._init_params(X, 2, R, 1e-6, generator=g,
                                    init_type='minmax')
    mu0[::2, 0] = 4.0
    cov0[::2, 0] = 1e-6 * torch.eye(2, dtype=torch.float64)
    dense_t, dense_v = train.reshape(R, N), val.reshape(R, N)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for n_chunk in (500, 2400):
            ref = E.em_fit(X, dense_t, w0, mu0, cov0, em_chunk=1,
                           threshold_fit=1e-3, max_iter=40, n_chunk=n_chunk)
            vref = E.val_ll(X, dense_v, *ref[:3], em_chunk=1, n_chunk=n_chunk)
            for em_chunk in (R, 3, 1):
                out = E.em_fit(X, train, w0, mu0, cov0, em_chunk=em_chunk,
                               threshold_fit=1e-3, max_iter=40,
                               n_chunk=n_chunk)
                for a, b in zip(ref, out):
                    assert torch.equal(a, b), (n_chunk, em_chunk)
                assert torch.equal(
                    vref, E.val_ll(X, val, *out[:3], em_chunk=em_chunk,
                                   n_chunk=n_chunk))


def test_streamed_path_holds_no_full_weight_copies():
    # with n_chunk << N the streamed
    # em_fit/val_ll held N-sized per-replicate weight copies (the mask
    # gather, the convergence compaction, val_ll's s_val[gi]) and peaked
    # 18-21x the model at N=4e5, n_chunk=4096, K=3 on the GB10
    if not torch.cuda.is_available():
        pytest.skip('peak-memory measurement needs a CUDA device')
    E = gmm_mi_torch.estimator
    N, R, K, nc = 400_000, 32, 3, 4096
    X = torch.randn(N, 2, device='cuda', dtype=torch.float32)
    train, val = selection._cv_masks(N, 2, 16, torch.float32, device='cuda')
    g = torch.Generator(device='cuda').manual_seed(0)
    w, mu, cov = em._init_params(X, K, R, 1e-6, generator=g,
                                 init_type='minmax', em_chunk=R)
    model = (R * chunking._em_bytes_per_replicate(N, K, 2, torch.float32, nc)
             + chunking._em_fixed_bytes(N, 2, torch.float32, nc))
    E.em_fit(X, train, w, mu, cov, em_chunk=R, max_iter=2, n_chunk=nc)
    for fn in (lambda: E.em_fit(X, train, w, mu, cov, em_chunk=R, max_iter=6,
                                n_chunk=nc),
               lambda: E.val_ll(X, val, w, mu, cov, em_chunk=R, n_chunk=nc)):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        fn()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        assert peak < 2.0 * model, peak / model


def test_val_ll_streams_rerouted_replicates():
    # val_ll scored rerouted (collapsed) replicates in
    # one broadcast legacy pass over N while em_fit streamed them at the
    # model-derived sample chunk — 3.1x the em budget at d=2 K=20, 9.1x at
    # d=8 K=20 on the GB10, OOM-retry chains on 'auto'. Pins: the shared
    # chunk helper, values at reduction order against the unchunked
    # evaluation (CPU), and the peak under the em budget (CUDA).
    E = gmm_mi_torch.estimator
    if constants._EM_KERNEL != 'gemm':
        pytest.skip('the reroute partition exists only under the GEMM kernels')
    assert chunking._legacy_sample_chunk(20000, 5, 4, torch.float32) \
        == chunking._legacy_sample_chunk(20000, 5, 4, torch.float64)
    g = torch.Generator().manual_seed(0)
    X = torch.randn(6000, 2, generator=g, dtype=torch.float32)
    X = (X - X.mean(0)) / X.std(0)
    w, mu, cov = em._init_params(X, 3, 8, 1e-6, generator=g, init_type='minmax')
    mu[::2, 0] = 4.0
    cov[::2, 0] = 1e-6 * torch.eye(2)
    s = torch.rand(8, 6000, generator=g) + 0.5
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        got = E.val_ll(X, s, w, mu, cov, em_chunk=8)
        chol, _ = gaussian._chol(cov)
        ref = (E.gmm_score(X.expand(8, 6000, 2), w, mu, chol) * s).sum(1) \
            / s.sum(1)
        assert torch.allclose(got, ref, rtol=1e-5, atol=1e-6)
        per = torch.cat([E.val_ll(X, s[r:r + 1], w[r:r + 1], mu[r:r + 1],
                                  cov[r:r + 1]) for r in range(8)])
        assert torch.equal(got, per)              # em_chunk-invariant
    if torch.cuda.is_available():
        N, R, K, d = 20000, 16, 20, 8
        Xc = torch.randn(N, d, device='cuda', dtype=torch.float32)
        gc = torch.Generator(device='cuda').manual_seed(0)
        w, mu, cov = em._init_params(Xc, K, R, 1e-6, generator=gc,
                                     init_type='minmax', em_chunk=R)
        mu[:, 0] = 4.0
        cov[:, 0] = 1e-6 * torch.eye(d, device='cuda')
        ones = torch.ones(R, N, device='cuda')
        model = (R * chunking._em_bytes_per_replicate(N, K, d, torch.float32)
                 + chunking._em_fixed_bytes(N, d, torch.float32))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            E.val_ll(Xc, ones, w, mu, cov, em_chunk=R)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            E.val_ll(Xc, ones, w, mu, cov, em_chunk=R)
            torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        assert peak < 1.0 * model, peak / model     # v0.5.0: 9.13x


def test_init_streams_with_n_chunk_same_draw():
    # the default and k-means inits ran over the full
    # N per replicate whatever n_chunk, binding on memory before EM at
    # large N. With n_chunk they now stream in two passes, and the draw is
    # made in fixed blocks from each replicate's generator on both paths,
    # so it is bitwise the same for every n_chunk and em_chunk on CPU and
    # CUDA (pinned through the _init_draw_block seam); the streamed
    # parameters agree with the single pass at reduction order.
    E = gmm_mi_torch.estimator
    orig = em._init_draw_block
    for dev in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
        for dt, tol in ((torch.float64, 1e-12), (torch.float32, 2e-4)):
            X = torch.randn(50_003, 3, generator=torch.Generator().manual_seed(0),
                            dtype=dt).to(dev) * 2 + 5
            ak = torch.arange(1, 4, device=dev).repeat_interleave(4)   # R=12
            runs = {}
            for nc in (None, 2000, 20000):
                seen = []

                def spy(out, gen, seen=seen):
                    orig(out, gen)
                    seen.append(out.detach().clone().flatten())
                _set_everywhere('_init_draw_block', spy)
                try:
                    g = torch.Generator(device=dev).manual_seed(11)
                    out = em._init_params(X, 3, 12, 1e-6, generator=g,
                                          active_k=ak, em_chunk=12, n_chunk=nc)
                finally:
                    _set_everywhere('_init_draw_block', orig)
                runs[nc] = (out, torch.cat(seen))
            params0, draw0 = runs[None]
            for nc in (2000, 20000):
                params, draw = runs[nc]
                # one replicate chunk: pass 1 then pass 2, each the single
                # pass's block sequence
                assert draw.numel() == 2 * draw0.numel()
                assert torch.equal(draw[:draw0.numel()], draw0), (dev, dt, nc)
                assert torch.equal(draw[draw0.numel():], draw0), (dev, dt, nc)
                for a, b in zip(params, params0):
                    assert torch.allclose(a, b, rtol=tol, atol=tol), (dev, dt, nc)
            # em_chunk-invariance of the streamed init (bitwise: same
            # chunk sums in the same order per replicate)
            g = torch.Generator(device=dev).manual_seed(11)
            out5 = em._init_params(X, 3, 12, 1e-6, generator=g, active_k=ak,
                                   em_chunk=5, n_chunk=20000)
            for a, b in zip(out5, runs[20000][0]):
                if dev == 'cpu':
                    assert torch.equal(a, b), dt
                else:       # CUDA reductions depend on the batch size
                    assert torch.allclose(a, b, rtol=tol, atol=tol), dt
            # k-means: identical labels in both passes, parameters at
            # reduction order
            g = torch.Generator(device=dev).manual_seed(3)
            k0 = em._init_params(X, 3, 6, 1e-6, generator=g, init_type='kmeans')
            g = torch.Generator(device=dev).manual_seed(3)
            k1 = em._init_params(X, 3, 6, 1e-6, generator=g, init_type='kmeans',
                                 n_chunk=7000)
            for a, b in zip(k0, k1):
                assert torch.allclose(a, b, rtol=tol, atol=tol), (dev, dt)
    assert chunking._init_sample_chunk(10**6, 2000) == constants._INIT_DRAW_BLOCK
    assert chunking._init_sample_chunk(10**6, 40000) == 2 * constants._INIT_DRAW_BLOCK
    assert chunking._init_sample_chunk(5000, 40000) == 5000
    assert chunking._init_bytes_per_replicate(10**6, 20, 8, torch.float32,
                                              'random_responsibilities', 2000) \
        == chunking._init_bytes_per_replicate(constants._INIT_DRAW_BLOCK, 20, 8,
                                              torch.float32,
                                              'random_responsibilities')


def test_init_hopeless_case_raises_readably():
    # without n_chunk at huge N the init stage cannot fit even one replicate;
    # 'auto' used to request chunk 1 and die with an uncaught OutOfMemoryError
    # after the first allocation. Now a RuntimeError at entry names the
    # two ways out. CUDA only (the check reads the device's free memory).
    if not torch.cuda.is_available():
        pytest.skip('the check reads CUDA free memory')
    E = gmm_mi_torch.estimator
    saved = (torch.cuda.mem_get_info, torch.cuda.memory_reserved,
             torch.cuda.memory_allocated)
    # the free-memory query adds torch's cached blocks (batch 5), so pin
    # those too: earlier CUDA tests leave hundreds of MiB in the cache
    torch.cuda.mem_get_info = lambda dev=None: (64 * 2**20, 2**40)
    torch.cuda.memory_reserved = lambda dev=None: 0
    torch.cuda.memory_allocated = lambda dev=None: 0
    try:
        X = torch.randn(200_000, 8, device='cuda', dtype=torch.float32)
        with pytest.raises(RuntimeError, match="n_chunk.*'minmax'"):
            E._select_and_fit(
                X,
                dict(protocol='batched', fixed_components_number=None,
                     max_components=20, n_folds=2, n_inits=3,
                     metric_method='valid', threshold_components=1e-5,
                     patience=1),
                dict(reg_covar=1e-6, threshold_fit=1e-5, max_iter=2,
                     em_chunk='auto', n_chunk=None,
                     init_type='random_responsibilities', scale=None, seed=0))
        # with n_chunk the init streams and the same call proceeds
        k, params = E._select_and_fit(
            X[:20000],
            dict(protocol='batched', fixed_components_number=None,
                 max_components=2, n_folds=2, n_inits=1,
                 metric_method='valid', threshold_components=1e-5,
                 patience=1),
            dict(reg_covar=1e-6, threshold_fit=1e-5, max_iter=2,
                 em_chunk='auto', n_chunk=4096,
                 init_type='random_responsibilities', scale=None, seed=0))
        assert k >= 1
    finally:
        (torch.cuda.mem_get_info, torch.cuda.memory_reserved,
         torch.cuda.memory_allocated) = saved


def test_streamed_init_peak_under_model():
    if not torch.cuda.is_available():
        pytest.skip('peak-memory measurement needs a CUDA device')
    E = gmm_mi_torch.estimator
    N, R, K, d, nc = 400_000, 16, 20, 8, 16384
    X = torch.randn(N, d, device='cuda', dtype=torch.float32)
    for init in ('random_responsibilities', 'kmeans'):
        g = torch.Generator(device='cuda').manual_seed(0)
        em._init_params(X, K, 2, 1e-6, generator=g, init_type=init, em_chunk=2,
                        n_chunk=nc)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        g = torch.Generator(device='cuda').manual_seed(0)
        em._init_params(X, K, R, 1e-6, generator=g, init_type=init, em_chunk=R,
                        n_chunk=nc)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        model = R * chunking._init_bytes_per_replicate(N, K, d, torch.float32, init, nc)
        # v0.5.0 ran this over the full N: 24x this model's sample chunk
        assert peak <= model, (init, peak / model)


def test_entry_coercions_count_like_arguments():
    # n_chunk, threshold_fit, patience,
    # em_chunk and mc_chunk fail at entry under their own names; a float
    # n_chunk used to die inside the first streamed EM step after the init
    # stage, em_chunk=2.7 ran as 2, threshold_fit='x' died in the stop test
    E = gmm_mi_torch.estimator
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    common = dict(max_components=2, n_bootstrap=0, mc_samples=100)
    with pytest.raises(TypeError, match='n_chunk'):
        estimate(X, 'MI', n_chunk=2.5e2, **common)
    with pytest.raises(ValueError, match='n_chunk'):
        estimate(X, 'MI', n_chunk=0, **common)
    with pytest.raises(TypeError, match='em_chunk'):
        estimate(X, 'MI', em_chunk=2.7, **common)
    with pytest.raises(TypeError, match='mc_chunk'):
        estimate(X, 'MI', mc_chunk=1.5, **common)
    with pytest.raises(ValueError, match="em_chunk must be"):
        estimate(X, 'MI', em_chunk='big', **common)
    with pytest.raises(TypeError, match='threshold_fit'):
        estimate(X, 'MI', threshold_fit='x', **common)
    for bad in (0.0, -1e-5, float('nan')):
        with pytest.raises(ValueError, match='threshold_fit'):
            estimate(X, 'MI', threshold_fit=bad, **common)
    with pytest.raises(TypeError, match='patience'):
        estimate(X, 'MI', protocol='sequential', patience=1.5, **common)
    with pytest.raises(ValueError, match='patience'):
        estimate(X, 'MI', protocol='sequential', patience=0, **common)
    with pytest.raises(TypeError, match='n_chunk'):
        estimate_categorical(X[:, 0], (X[:, 1] > 0).astype(int), n_chunk=1e2,
                             max_components=1, n_bootstrap=0, mc_samples=100)
    # bool is an int (operator.index(True) == 1), as for every other count
    assert chunking._resolve_chunk(True, 10, 1, 'cpu', name='mc_chunk') == 1
    assert chunking._resolve_chunk(np.int64(3), 10, 1, 'cpu') == 3


def test_mc_chunk_validated_at_entry(monkeypatch):
    # v0.7.2: mc_chunk's type/sign check runs at entry in both public
    # estimators (it used to run only after component selection, and in
    # estimate_categorical after every category's bootstrap); a spy on
    # _select_and_fit proves no selection work is spent first
    E = gmm_mi_torch.estimator
    calls = []

    def spy(*args, **kwargs):
        calls.append(1)
        raise AssertionError('_select_and_fit reached')
    _patch_everywhere(monkeypatch, '_select_and_fit', spy)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    Y = (X[:, 1] > 0).astype(int)
    common = dict(max_components=2, n_bootstrap=2, mc_samples=100)
    for bad, exc in ((2.5, TypeError), ('bad', ValueError), (0, ValueError)):
        with pytest.raises(exc, match='mc_chunk'):
            estimate(X, 'MI', mc_chunk=bad, **common)
        with pytest.raises(exc, match='mc_chunk'):
            estimate_categorical(X[:, 0], Y, mc_chunk=bad, **common)
    assert calls == []
    # the stand-in is installed: with a valid mc_chunk both estimators reach
    # it, so the checks above show validation runs before selection
    with pytest.raises(AssertionError, match='_select_and_fit reached'):
        estimate(X, 'MI', **common)
    with pytest.raises(AssertionError, match='_select_and_fit reached'):
        estimate_categorical(X[:, 0], Y, **common)
    assert calls == [1, 1]


def test_selection_masks_single_nonfinite_metric(monkeypatch):
    # one non-finite replicate metric used to
    # give an IndexError ('valid'), a silently selected NaN k (aic/bic) or
    # a consumed patience step (sequential). Inject it through val_ll.
    E = gmm_mi_torch.estimator
    rng = np.random.default_rng(1)
    X = torch.as_tensor(rng.multivariate_normal([0, 0], [[1, .6], [.6, 1]], 1500))
    orig = E.val_ll

    def poison(k_bad, only_once):
        state = {'n': 0}

        def spy(Xs, s, w, mu, cov, n_chunk=None, em_chunk=None):
            out = orig(Xs, s, w, mu, cov, n_chunk=n_chunk, em_chunk=em_chunk)
            state['n'] += 1
            if only_once and state['n'] != 1:
                return out
            out = out.clone()
            R = out.shape[0]
            if R >= 6:      # batched: rows of k_bad (6 fits per k: I=3, F=2)
                out[(k_bad - 1) * 6] = float('nan')
            return out
        return spy
    ref = E.select_batched(X, max_components=4, init_type='minmax', seed=3)
    _patch_everywhere(monkeypatch, 'val_ll', poison(2, only_once=True))
    k, params, hist = E.select_batched(X, max_components=4, init_type='minmax',
                                       seed=3)
    assert k == ref[0] and math.isnan(hist[2][0])     # k=2 masked, same answer
    # aic/bic: the discriminating injection is at the k the clean run selects
    # (k=1 here), all of its inits — v0.6.0 refit from the NaN init's params
    # and selected it on the refit's finite criterion; now a k whose every
    # CV fit diverged is not a candidate
    assert ref[0] == 1

    def poison_all(k_bad):
        state = {'n': 0}

        def spy(Xs, s, w, mu, cov, n_chunk=None, em_chunk=None):
            out = orig(Xs, s, w, mu, cov, n_chunk=n_chunk, em_chunk=em_chunk)
            state['n'] += 1
            if state['n'] == 1:
                out = out.clone()
                out[(k_bad - 1) * 6:k_bad * 6] = float('nan')
            return out
        return spy
    for mm in ('aic', 'bic'):
        _patch_everywhere(monkeypatch, 'val_ll', poison_all(1))
        k2, _, hist2 = E.select_batched(X, max_components=4, init_type='minmax',
                                        seed=3, metric_method=mm)
        assert k2 != 1 and math.isnan(hist2[1][0])
    _patch_everywhere(monkeypatch, 'val_ll', orig)
    # sequential: a NaN at k=1 is skipped without consuming patience
    calls = {'n': 0}

    def spy_seq(Xs, s, w, mu, cov, n_chunk=None, em_chunk=None):
        out = orig(Xs, s, w, mu, cov, n_chunk=n_chunk, em_chunk=em_chunk)
        calls['n'] += 1
        if calls['n'] == 1:
            out = out.clone()
            out[0] = float('nan')
        return out
    _patch_everywhere(monkeypatch, 'val_ll', spy_seq)
    with pytest.warns(RuntimeWarning, match='k=1 skipped'):
        k3, _, hist3 = E.select_sequential(X, max_components=3, patience=1,
                                           init_type='minmax', seed=3)
    assert k3 >= 2 and math.isnan(hist3[1][0]) and 3 in hist3
    # finite data: the masked rules are the old rules (pinned by the
    # reference comparison; here the k equality above)


def test_device_types_other_than_cpu_cuda_rejected():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    for dev in ('mps', 'meta', 'xpu'):
        with pytest.raises(ValueError, match="only 'cpu' and 'cuda"):
            estimate(X, 'MI', device=dev, max_components=2, n_bootstrap=0,
                     mc_samples=100)


def test_categorical_missing_string_labels_rejected():
    # None / NaN among string labels used to raise np.unique's
    # TypeError about str vs float
    rng = np.random.default_rng(0)
    X = rng.normal(size=12)
    for Y in (np.array(['a', 'b', None, 'a', 'b', 'a'] * 2, dtype=object),
              np.array(['a', 'b', float('nan'), 'a', 'b', 'a'] * 2, dtype=object)):
        with pytest.raises(ValueError, match='missing label'):
            estimate_categorical(X, Y, max_components=1, n_bootstrap=0,
                                 mc_samples=100)
    with pytest.raises(ValueError, match='label types'):
        estimate_categorical(X, np.array(['a', 1, 'a', 1, 'a', 1] * 2,
                                         dtype=object), max_components=1,
                             n_bootstrap=0, mc_samples=100)


def test_score_samples_dataframe_and_shape_message():
    pd = pytest.importorskip('pandas')
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.multivariate_normal([0, 0], [[1, .5], [.5, 1]], 400),
                      columns=['a', 'b'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        m, s, fit = estimate(df, 'MI', max_components=2, n_bootstrap=2,
                             mc_samples=500, return_fit=True)
    assert np.allclose(fit.score_samples(df), fit.score_samples(df.to_numpy()))
    with pytest.raises(ValueError, match=r'found \(3,\)'):
        fit.score_samples(np.zeros(3))


def test_collapsed_component_offdiagonal_bound():
    # both M-steps restored only the diagonal to
    # the reg_covar floor, leaving the off-diagonal roundoff residue of a
    # component collapsed on exact duplicates far above it; _chol's
    # escalation (scaled to the diagonal) could not reach it and the whole
    # estimate aborted at float32 for reg_covar ~1e-10. The off-diagonals
    # of clamped components are now bounded PSD-consistently; non-clamped
    # components pass through bitwise.
    E = gmm_mi_torch.estimator
    rng = np.random.default_rng(0)
    base = rng.multivariate_normal([0, 0], [[1, .5], [.5, 1]], 3000)
    X = np.concatenate([base, np.tile(np.array([[2.0, -1.0]]), (1500, 1))])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        m32, s32 = estimate(X, 'MI', max_components=3, n_bootstrap=2,
                            mc_samples=2000, dtype=torch.float32,
                            reg_covar=1e-10)
        m64, s64 = estimate(X, 'MI', max_components=3, n_bootstrap=2,
                            mc_samples=2000, dtype=torch.float64,
                            reg_covar=1e-10)
    assert np.isfinite(m32) and abs(m32 - m64) < 10 * (s32 + s64 + 0.02)
    # d=3: the pairwise bound alone can leave lambda_min ~ -reg; the matrix
    # is then within the escalation's reach (completes with warnings)
    X3 = np.concatenate([rng.multivariate_normal([0, 0, 0], np.eye(3), 3000),
                         np.tile(np.array([[2.0, -1.0, 0.5]]), (1500, 1))])
    with warnings.catch_warnings(record=True) as rec3:
        warnings.simplefilter('always')
        m3, s3 = estimate(X3, 'TC', max_components=3, n_bootstrap=2,
                          mc_samples=2000, dtype=torch.float32,
                          reg_covar=1e-10)
    assert np.isfinite(m3)
    # the 2-D case repaired at least one factorisation (v0.6.0 aborted) —
    # under the GEMM kernel only: its M-step's cancellation residue is what
    # leaves the collapsed component's off-diagonals above the floor; the
    # legacy centred kernel completes the same case with nothing to repair
    # (no warning at all, on CPU and CUDA), so the completion assertions
    # above are the whole test there (v0.6.1's legacy legs failed here).
    if constants._EM_KERNEL == 'gemm':
        assert any('regularisation' in str(w.message) for w in rec)
    # d=3 at the helper level: with residue signs (+,+,-) the pairwise bound
    # leaves lambda_min ~ -reg, but the matrix is then within the
    # escalation's reach — one warning — where the raw matrix aborts
    reg3 = 1e-9
    C = torch.tensor([[[[reg3 / 2, 2e-6, 3e-6], [2e-6, reg3 / 2, -2.5e-6],
                        [3e-6, -2.5e-6, reg3 / 2]]]], dtype=torch.float32)
    raw = C.clone()
    torch.diagonal(raw, dim1=-2, dim2=-1).clamp_(min=reg3)   # the old clamp
    with pytest.raises(RuntimeError, match='raise reg_covar'):
        gaussian._chol(raw)
    bounded = em._restore_floor(C.clone(), reg3)
    assert torch.linalg.cholesky_ex(bounded)[1].item() != 0   # still indefinite
    with pytest.warns(RuntimeWarning, match='extra diagonal regularisation'):
        L, cov_rep = gaussian._chol(bounded)
    assert torch.linalg.cholesky_ex(cov_rep)[1].item() == 0
    # the helper: a clamped 2x2 with a large residue becomes factorisable,
    # an unclamped healthy matrix is untouched bitwise
    reg = 1e-9
    bad = torch.tensor([[[[reg * 0.5, 2e-6], [2e-6, reg * 0.5]]]],
                       dtype=torch.float32)
    fixed = em._restore_floor(bad.clone(), reg)
    assert torch.linalg.cholesky_ex(fixed)[1].item() == 0
    healthy = torch.tensor([[[[1.0, 0.3], [0.3, 2.0]]]], dtype=torch.float32)
    assert torch.equal(em._restore_floor(healthy.clone(), reg), healthy)
    with pytest.raises(RuntimeError, match='raise reg_covar'):
        gaussian._chol(torch.tensor([[[[1e-12, 1e-3], [1e-3, 1e-12]]]],
                                    dtype=torch.float32))


# ----------------------------------------------------------------------
# the hoisted chunk callbacks (v0.8.0): each is
# called directly, at CPU float64
# ----------------------------------------------------------------------

def _hoist_data(N=600, d=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(N, d, dtype=torch.float64, generator=g)
    X[: N // 2] += 3.0
    return X


def test_hoisted_draw_init_blocks():
    E = gmm_mi_torch.estimator
    B0 = constants._INIT_DRAW_BLOCK
    c, K, seeds = 2, 2, (11, 12)
    n = 2 * B0 + 5
    full = torch.full((c, n, K), -1.0, dtype=torch.float64)
    assert em._draw_init_blocks(
        full, [torch.Generator().manual_seed(s) for s in seeds]) is None
    assert ((full >= 0) & (full < 1)).all()
    # row j is replicate j's own stream, drawn block by block
    ref = torch.empty(n, K, dtype=torch.float64)
    g = torch.Generator().manual_seed(seeds[1])
    for b in range(0, n, B0):
        ref[b:b + B0].uniform_(generator=g)
    assert torch.equal(full[1], ref)
    # whole-block pieces with the generators carried over give the same draw
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    head = torch.empty(c, B0, K, dtype=torch.float64)
    tail = torch.empty(c, n - B0, K, dtype=torch.float64)
    em._draw_init_blocks(head, gens)
    em._draw_init_blocks(tail, gens)
    assert torch.equal(torch.cat([head, tail], 1), full)


def test_hoisted_normalise_responsibilities():
    E = gmm_mi_torch.estimator
    r = torch.rand(2, 5, 3, dtype=torch.float64,
                   generator=torch.Generator().manual_seed(0))
    out = em._normalise_responsibilities(r.clone(), None)
    assert out.shape == (2, 5, 3)
    assert torch.allclose(out.sum(-1), torch.ones(2, 5, dtype=torch.float64))
    buf = r.clone()
    out = em._normalise_responsibilities(buf, torch.tensor([3, 2]))
    assert out is buf                                        # in place
    assert (out[1, :, 2] == 0).all() and (out[0] > 0).all()
    assert torch.allclose(out.sum(-1), torch.ones(2, 5, dtype=torch.float64))


def test_hoisted_init_mstep_random():
    E = gmm_mi_torch.estimator
    X = _hoist_data()
    R, K, d = 4, 3, X.shape[1]
    seeds = list(range(100, 100 + R))
    w, mu, cov = em._init_mstep_random(slice(0, R), X, seeds, None, K, 1e-6,
                                       None)
    assert w.shape == (R, K) and mu.shape == (R, K, d)
    assert cov.shape == (R, K, d, d)
    assert torch.allclose(w.sum(-1), torch.ones(R, dtype=torch.float64))
    # a sub-slice is the matching rows of the full call
    part = em._init_mstep_random(slice(1, 3), X, seeds, None, K, 1e-6, None)
    for a, b in zip((w, mu, cov), part):
        assert torch.allclose(a[1:3], b, rtol=0, atol=1e-12)
    # dead components (active_k) get zero weight; the streamed two-pass
    # path agrees with the single pass
    ak = torch.tensor([3, 2, 1, 3])
    w1, mu1, cov1 = em._init_mstep_random(slice(0, R), X, seeds, ak, K, 1e-6,
                                          None)
    assert (w1[1, 2:] == 0).all() and (w1[2, 1:] == 0).all()
    w2, mu2, cov2 = em._init_mstep_random(slice(0, R), X, seeds, ak, K, 1e-6,
                                          constants._INIT_DRAW_BLOCK)
    for a, b in ((w1, w2), (mu1, mu2), (cov1, cov2)):
        assert torch.allclose(a, b, rtol=0, atol=1e-10)


def test_hoisted_hard_assignments():
    E = gmm_mi_torch.estimator
    Xc = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.1, 0.0]],
                      dtype=torch.float64)
    Cc = torch.tensor([[[0.0, 0.0], [10.0, 0.0], [0.05, 0.0]]],
                      dtype=torch.float64)                       # (1,3,2)
    al = torch.tensor([[True, True, False]])
    big = torch.finfo(torch.float64).max
    oh = em._hard_assignments(Xc, (Xc ** 2).sum(-1), Cc, al, big)
    assert oh.shape == (1, 3, 3) and oh.dtype == torch.float64
    assert torch.equal(oh.sum(-1), torch.ones(1, 3, dtype=torch.float64))
    # the dead third centre (nearest to the third sample) is never chosen
    assert oh[0].argmax(-1).tolist() == [0, 1, 0]


def test_hoisted_finish_kmeans_params():
    E = gmm_mi_torch.estimator
    d = 2
    eye = torch.eye(d, dtype=torch.float64)
    w = torch.tensor([[0.5, 0.3, 0.2]], dtype=torch.float64)
    mu = torch.ones(1, 3, d, dtype=torch.float64)
    cov = 2.0 * eye.expand(1, 3, d, d).clone()
    Nk = torch.tensor([[5.0, 0.0, 3.0]], dtype=torch.float64)    # one empty
    al = torch.tensor([[True, True, False]])                     # one dead
    w2, mu2, cov2 = em._finish_kmeans_params(w, mu, cov, Nk, al, eye)
    assert w2.shape == (1, 3) and mu2.shape == (1, 3, d)
    assert cov2.shape == (1, 3, d, d)
    assert torch.equal(w2, torch.tensor([[1.0, 0.0, 0.0]],
                                        dtype=torch.float64))
    assert (mu2[0, 1:] == 0).all() and torch.equal(cov2[0, 2], eye)
    assert torch.equal(cov2[0, 0], cov[0, 0])


def test_hoisted_kmeans_assign_stats():
    E = gmm_mi_torch.estimator
    X = _hoist_data()
    R, K, d = 3, 2, X.shape[1]
    g = torch.Generator().manual_seed(1)
    C = X[torch.randint(0, X.shape[0], (R, K), generator=g)]     # (R,K,d)
    alive = torch.ones(R, K, dtype=torch.bool)
    alive[2, 1] = False
    x2 = (X ** 2).sum(-1)
    w, mu, cov = em._kmeans_assign_stats(slice(0, R), X, x2, C, alive, 1e-6,
                                         None)
    assert w.shape == (R, K) and mu.shape == (R, K, d)
    assert cov.shape == (R, K, d, d)
    assert torch.allclose(w.sum(-1), torch.ones(R, dtype=torch.float64))
    assert w[2, 1] == 0
    part = em._kmeans_assign_stats(slice(1, 3), X, x2, C, alive, 1e-6, None)
    for a, b in zip((w, mu, cov), part):
        assert torch.allclose(a[1:3], b, rtol=0, atol=1e-12)
    streamed = em._kmeans_assign_stats(slice(0, R), X, x2, C, alive, 1e-6,
                                       constants._INIT_DRAW_BLOCK)
    for a, b in zip((w, mu, cov), streamed):
        assert torch.allclose(a, b, rtol=0, atol=1e-10)


def _hoist_mixtures(B, K, d, seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.rand(B, K, dtype=torch.float64, generator=g) + 0.5
    w = w / w.sum(-1, keepdim=True)
    mu = 2.0 * torch.randn(B, K, d, dtype=torch.float64, generator=g)
    A = 0.3 * torch.randn(B, K, d, d, dtype=torch.float64, generator=g)
    cov = A @ A.transpose(-1, -2) + torch.eye(d, dtype=torch.float64)
    return w, mu, cov


def test_hoisted_mc_stage():
    E = gmm_mi_torch.estimator
    B = 4
    w, mu, cov = _hoist_mixtures(B, 2, 2, seed=3)
    chol, cov = gaussian._chol(cov)
    kw = dict(w=w, mu=mu, cov=cov, chol=chol, quantity='MI',
              mc_samples=500, seed=7, n_replicates=B)
    full = E._mc_stage(slice(0, B), **kw)
    assert full.shape == (B,) and torch.isfinite(full).all()
    # the same seed gives the same values, bitwise
    assert torch.equal(E._mc_stage(slice(0, B), **kw), full)
    # a sub-slice is the matching sub-range (per-replicate streams), and a
    # slice past the end is clipped to n_replicates
    assert torch.equal(E._mc_stage(slice(1, 3), **kw), full[1:3])
    assert torch.equal(E._mc_stage(slice(2, 8), **kw), full[2:])
    # a different seed moves the values
    assert not torch.equal(E._mc_stage(slice(0, B), **{**kw, 'seed': 8}),
                           full)


def test_hoisted_mc_stage_categorical():
    E = gmm_mi_torch.estimator
    B, C = 3, 2
    fits = []
    for ci in range(C):
        w, mu, cov = _hoist_mixtures(B, 2, 1, seed=10 + ci)
        mu = mu + 3.0 * ci
        chol, cov = gaussian._chol(cov)
        fits.append(E.CategoryFit(w, mu, cov, chol))
    pi = torch.tensor([0.4, 0.6], dtype=torch.float64)
    kw = dict(fits=fits, pi=pi, logpi=torch.log(pi), mc_samples=400,
              seed=5, n_replicates=B)
    total = torch.zeros(B, dtype=torch.float64)
    for ci in range(C):
        full = E._mc_stage_categorical(slice(0, B), ci=ci, **kw)
        assert full.shape == (B,) and torch.isfinite(full).all()
        assert torch.equal(E._mc_stage_categorical(slice(0, B), ci=ci, **kw),
                           full)
        assert torch.equal(E._mc_stage_categorical(slice(1, 3), ci=ci, **kw),
                           full[1:3])
        total += full
    assert (total > 0).all()                     # well-separated categories


# the products whose inner dimension can be 1 (gaussian._matmul): their
# operand shapes, as given to the matrix product
_OUTER_PRODUCT_SHAPES = (
    ((7, 5, 1), (7, 1, 3)),          # (B,n,1) @ (B,1,m)
    ((4, 3, 1, 1), (4, 3, 1, 1)),    # d = 1: Y^T Y, P mu, L eps
    ((9, 1, 1), (9, 1, 1)),          # d = 1: chol eps in gmm_sample
    ((4, 3, 1), (1, 1, 5)),          # a chunk or tail of one sample
    ((4, 3, 1), (1, 1, 2)),          # the same, d = 1
)


def _bits(x):
    x = x.contiguous().view(-1)
    return x.view(torch.int32 if x.dtype == torch.float32 else torch.int64)


def test_matmul_helper_matches_matmul():
    # the elementwise form of an outer product, and gaussian._matmul, equal
    # torch.matmul bit for bit on every device present. The reference is
    # the CPU product: on a GPU, torch 2.13 sends these shapes to a kernel
    # it compiles at first use, which this test must not depend on, and the
    # CPU product of one term is the correctly rounded product, as is the
    # elementwise one on either device
    g = torch.Generator().manual_seed(0)
    devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    for dev in devices:
        for dt in (torch.float32, torch.float64):
            for sa, sb in _OUTER_PRODUCT_SHAPES:
                for _ in range(20):
                    a = torch.randn(*sa, dtype=dt, generator=g)
                    b = torch.randn(*sb, dtype=dt, generator=g)
                    ref = torch.matmul(a, b)
                    a_d, b_d = a.to(dev), b.to(dev)
                    for got in (a_d * b_d, gaussian._matmul(a_d, b_d)):
                        got = got.cpu()
                        assert got.shape == ref.shape and got.dtype == dt
                        assert torch.equal(_bits(got), _bits(ref))


def _outer_products_on_cuda(fn):
    """
    Run fn and record the CUDA matrix products with inner dimension 1 that
    the package issues.

    Parameters
    ----------
    fn : callable
        Called with no arguments.

    Returns
    -------
    collections.Counter
        Counts keyed by the package line that issued the product.
    """
    import collections
    import traceback
    from torch.utils._python_dispatch import TorchDispatchMode
    pkg = os.path.dirname(os.path.abspath(gaussian.__file__)) + os.sep
    # torch 2.11 lowers a broadcast product to aten::mm, torch 2.13 sent
    # the same product to aten::bmm; for the add forms the first matrix
    # is the second argument
    first = {'aten::mm': 0, 'aten::bmm': 0, 'aten::addmm': 1,
             'aten::baddbmm': 1}
    sites = collections.Counter()

    class Spy(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            i = first.get(func._schema.name)
            if i is not None and args[i].is_cuda and args[i].shape[-1] == 1:
                fr = [f for f in traceback.extract_stack()
                      if os.path.abspath(f.filename).startswith(pkg)]
                key = (f'{os.path.basename(fr[-1].filename)}:{fr[-1].lineno}'
                       if fr else 'outside the package')
                sites[f'{func._schema.name} {key}'] += 1
            return func(*args, **(kwargs or {}))

    with Spy():
        fn()
    return sites


def test_no_outer_product_matmul_one_dimensional_cuda():
    # a one-dimensional fit (estimate_categorical) issues no CUDA matrix
    # product with inner dimension 1: torch 2.13 sends those to a kernel
    # it compiles at first use, which fails without the Python headers.
    # randomized_kmeans reaches the initialisation's product as well
    if not torch.cuda.is_available():
        pytest.skip('the products in question are CUDA products')
    rng = np.random.default_rng(4)
    Y = rng.integers(0, 2, 600)
    X = rng.normal(2.0 * Y, 1.0)
    for dt in (torch.float32, torch.float64):
        out = []
        sites = _outer_products_on_cuda(lambda: out.append(estimate_categorical(
            X, Y, max_components=2, n_bootstrap=2, mc_samples=500,
            init_type='randomized_kmeans', device='cuda', dtype=dt)))
        assert not sites, (dt, dict(sites))
        assert np.isfinite(out[0][0])


def test_no_outer_product_matmul_one_sample_tail_cuda():
    # a two-column fit whose M-step meets a block or chunk of one sample
    # issues no CUDA matrix product with inner dimension 1: at float32,
    # N mod 512 = 1; at float64, a last streamed chunk of one sample
    if not torch.cuda.is_available():
        pytest.skip('the products in question are CUDA products')
    rng = np.random.default_rng(5)
    z = rng.normal(size=(1025, 2))
    X = np.column_stack([z[:, 0], 0.6 * z[:, 0] + 0.8 * z[:, 1]])
    kw = dict(max_components=2, n_bootstrap=2, mc_samples=500, device='cuda')
    cases = ((X, dict(dtype=torch.float32)),
             (X[:1000], dict(dtype=torch.float64, n_chunk=333)))
    for data, extra in cases:
        out = []
        sites = _outer_products_on_cuda(
            lambda: out.append(estimate(data, 'MI', **kw, **extra)))
        assert not sites, (extra, dict(sites))
        assert np.isfinite(out[0][0])


def _toy_encoder(n, seed, loading=(0.99, 0.95, 0.8, 0.0)):
    # latents z_j = loading_j source_j + sigma_j noise_j, with correlated
    # unit-Gaussian sources and loading_j^2 + sigma_j^2 = 1 (a loading of 0
    # is pure prior noise): I(x; z_j) = KL_j = -log sigma_j, and the latents
    # are jointly Gaussian
    rng = np.random.default_rng(seed)
    loading = np.array(loading)
    sigma = np.sqrt(1.0 - loading ** 2)
    corr = np.eye(4)
    corr[0, 1] = corr[1, 0] = 0.5
    corr[2, 3] = corr[3, 2] = -0.3
    mu = rng.multivariate_normal(np.zeros(4), corr, n) * loading
    logvar = np.broadcast_to(2.0 * np.log(sigma), mu.shape).copy()
    z = mu + sigma * rng.normal(size=mu.shape)
    return mu, logvar, z, -np.log(sigma)


def _direct_latent_terms(mu, logvar, z):
    # the integrand log q(z_j|x) - log q(z_j) for every draw and latent, by
    # one (draw, component) array per latent with no chunks: under the full
    # mixture, and with the draw's own Gaussian left out
    n, d = mu.shape
    full, leave_one_out = np.empty((n, d)), np.empty((n, d))
    for j in range(d):
        log_q = -0.5 * ((z[:, j, None] - mu[None, :, j]) ** 2
                        / np.exp(logvar[None, :, j]) + logvar[None, :, j]
                        + np.log(2.0 * np.pi))
        own = np.diag(log_q).copy()
        full[:, j] = own - (np.logaddexp.reduce(log_q, axis=1) - np.log(n))
        np.fill_diagonal(log_q, -np.inf)
        leave_one_out[:, j] = own - (np.logaddexp.reduce(log_q, axis=1)
                                     - np.log(n - 1))
    return full, leave_one_out


class _RecordedEstimate:
    # stands in for estimate inside gmm_mi_torch.latent: records each call
    # and returns a fixed (tc, tc_std, k)
    def __init__(self, tc=0.1, tc_std=0.01, k=2):
        self.result, self.calls = (tc, tc_std, k), []

    def __call__(self, X, quantity, **kwargs):
        self.calls.append((X, quantity, kwargs))
        return self.result


# cheap total-correlation fits for the tests below, under estimate's default
# initialisation: no test here rests on a k-means initialisation
_TOY_TC = dict(max_components=3, n_bootstrap=20,
               init_type='random_responsibilities')
_TINY_TC = dict(max_components=2, n_bootstrap=2, mc_samples=2000,
                init_type='random_responsibilities')


def test_latent_information_analytic_toy():
    # every term against its known value on the toy encoder
    mu, logvar, z, analytic = _toy_encoder(4000, 0)
    r = latent_information(mu, logvar, z=z, tc_settings=_TOY_TC)
    kl, kl_se = r.kl.numpy(), r.kl_se.numpy()
    info, info_se = r.information.numpy(), r.information_se.numpy()
    loo = r.information_loo.numpy()
    for v in (r.kl, r.kl_se, r.information, r.information_se,
              r.information_loo):
        assert v.shape == (4,) and v.dtype == torch.float64 \
            and v.device.type == 'cpu'
    assert (np.abs(kl - analytic) <= SIGMAS * kl_se + 1e-12).all()
    # the full mixture is biased low and leave-one-out high: they bracket
    # the known value to within sampling error
    assert (info - SIGMAS * info_se - 1e-12 <= analytic).all()
    assert (analytic <= loo + SIGMAS * info_se + 1e-12).all()
    # the latents are Gaussian: the target is the TC of the sample covariance
    tc_sample = -0.5 * np.log(np.linalg.det(np.corrcoef(z.T)))
    assert abs(r.tc - tc_sample) <= SIGMAS * r.tc_std
    assert isinstance(r.tc_k, int) and 1 <= r.tc_k <= 3
    assert math.isclose(r.total, info.sum() - r.tc, abs_tol=1e-12)


def test_latent_information_matches_direct_computation(monkeypatch):
    # KL_j, both information values and every standard error equal a direct
    # computation without chunks, whatever the chunk; the total-correlation
    # values are fixed by a stand-in, so the total and its error are checked
    # exactly
    mu, logvar, z, _ = _toy_encoder(300, 1, loading=(0.999, 0.9, 0.5, 0.0))
    recorded = _RecordedEstimate(tc=0.1, tc_std=0.01, k=2)
    monkeypatch.setattr(latent, 'estimate', recorded)
    full, leave_one_out = _direct_latent_terms(mu, logvar, z)
    kl = 0.5 * (mu ** 2 + np.exp(logvar) - logvar - 1.0)
    root_n = np.sqrt(len(mu))
    for chunk in (7, 512, 10 ** 6):
        r = latent_information(mu, logvar, z=z, chunk=chunk)
        close = dict(rtol=0, atol=1e-10)
        np.testing.assert_allclose(r.kl.numpy(), kl.mean(0), **close)
        np.testing.assert_allclose(r.kl_se.numpy(),
                                   kl.std(0, ddof=1) / root_n, **close)
        np.testing.assert_allclose(r.information.numpy(), full.mean(0),
                                   **close)
        np.testing.assert_allclose(r.information_se.numpy(),
                                   full.std(0, ddof=1) / root_n, **close)
        np.testing.assert_allclose(r.information_loo.numpy(),
                                   leave_one_out.mean(0), **close)
        assert (r.tc, r.tc_std, r.tc_k) == (0.1, 0.01, 2)
        assert math.isclose(r.total, full.mean(0).sum() - 0.1, abs_tol=1e-10)
        sum_se = full.sum(1).std(ddof=1) / root_n
        assert math.isclose(r.total_se, math.hypot(sum_se, 0.01),
                            abs_tol=1e-10)
    assert len(recorded.calls) == 3


def test_latent_information_passes_settings_to_estimate(monkeypatch):
    # the total-correlation call: the drawn latents at float64, the three
    # defaults of this function, the caller's settings laid over them, and
    # seed, device and dtype passed on
    mu, logvar, _, _ = _toy_encoder(2000, 2)
    recorded = _RecordedEstimate()
    monkeypatch.setattr(latent, 'estimate', recorded)
    latent.latent_information(mu, logvar, seed=7, device='cpu',
                              dtype=torch.float32)
    latent.latent_information(mu, logvar, seed=7, device='cpu',
                              tc_settings=dict(max_components=5, n_inits=4))
    latent.latent_information(mu, logvar, seed=8, device='cpu')
    (z7, quantity, kwargs), (z7_again, _, laid_over), (z8, _, _) = \
        recorded.calls
    assert quantity == 'TC'
    assert kwargs == dict(seed=7, device=torch.device('cpu'),
                          dtype=torch.float32, return_k=True,
                          preprocess='gaussianise',
                          init_type='randomized_kmeans', max_components=80)
    assert laid_over['max_components'] == 5 and laid_over['n_inits'] == 4 \
        and laid_over['init_type'] == 'randomized_kmeans' \
        and laid_over['dtype'] == torch.float64
    # z is a draw from the encoder, set by the seed
    assert z7.dtype == torch.float64 and z7.shape == mu.shape
    scaled = ((z7.numpy() - mu) ** 2 / np.exp(logvar)).mean(0)
    assert (np.abs(scaled - 1.0) < 5.0 * np.sqrt(2.0 / len(mu))).all()
    assert torch.equal(z7, z7_again) and not torch.equal(z7, z8)


def test_latent_information_leave_one_out_stands_above_at_small_n():
    # a latent that holds about 4 nats, with 300 samples: the leave-one-out
    # value stands well above the full-mixture value and the known value
    # lies between them; for low-information latents the two agree
    mu, logvar, z, analytic = _toy_encoder(300, 1,
                                           loading=(0.9998, 0.5, 0.5, 0.0))
    r = latent_information(mu, logvar, z=z, tc_settings=_TINY_TC)
    gap = (r.information_loo - r.information).numpy()
    se = r.information_se.numpy()
    assert gap[0] > SIGMAS * se[0] and gap[0] > 0.2
    assert (np.abs(gap[1:]) <= SIGMAS * se[1:] + 1e-12).all()
    assert r.information[0] < analytic[0] < r.information_loo[0]


def test_latent_information_draws_z_from_seed():
    # without z the result is set by the seed, and KL_j does not depend on
    # the draw
    mu, logvar, _, _ = _toy_encoder(600, 2)
    a = latent_information(mu, logvar, seed=3, tc_settings=_TINY_TC)
    b = latent_information(mu, logvar, seed=3, tc_settings=_TINY_TC)
    c = latent_information(mu, logvar, seed=4, tc_settings=_TINY_TC)
    assert torch.allclose(a.information, b.information, rtol=0, atol=1e-12)
    assert not torch.allclose(a.information[:3], c.information[:3],
                              rtol=0, atol=1e-6)
    assert torch.allclose(a.kl, c.kl, rtol=0, atol=1e-12)


def test_latent_information_without_bootstrap_deviation():
    # one bootstrap replicate has no deviation: tc_std and total_se are
    # None, and the total is still returned
    mu, logvar, z, _ = _toy_encoder(600, 3)
    r = latent_information(mu, logvar, z=z,
                           tc_settings=dict(_TINY_TC, n_bootstrap=1))
    assert r.tc_std is None and r.total_se is None
    assert math.isclose(r.total, r.information.sum().item() - r.tc,
                        abs_tol=1e-12)


def test_latent_information_single_latent(monkeypatch):
    # one latent has no total correlation: no fit is made, tc is 0 and the
    # total is that latent's information
    mu, logvar, z, _ = _toy_encoder(300, 4)
    recorded = _RecordedEstimate()
    monkeypatch.setattr(latent, 'estimate', recorded)
    r = latent_information(mu[:, :1], logvar[:, :1], z=z[:, :1])
    assert recorded.calls == []
    assert (r.tc, r.tc_std, r.tc_k) == (0.0, 0.0, 0)
    assert r.total == r.information.item()
    assert math.isclose(r.total_se, r.information_se.item(), abs_tol=1e-12)


def test_latent_information_rejects_bad_inputs(monkeypatch):
    # each malformed input fails under its own name, and a wrong setting of
    # the fit fails in estimate, all before the pass over pairs of samples
    def not_reached(*args, **kwargs):
        raise AssertionError('the per-latent pass ran before the error')
    monkeypatch.setattr(latent, '_per_latent_information', not_reached)
    mu, logvar, z, _ = _toy_encoder(200, 4)
    bad_mu, bad_logvar = mu.copy(), logvar.copy()
    bad_mu[3, 1] = np.nan
    bad_logvar[3, 1] = -1600.0
    for args, kwargs, match in (
            ((mu, logvar[:, :3]), {}, 'must both have shape'),
            ((mu.T, logvar.T), {}, 'may be transposed'),
            ((bad_mu, logvar), {}, 'NaN or infinite'),
            ((mu, bad_logvar), {}, 'zero or infinite at float64'),
            ((mu, logvar), dict(z=z[:100]), 'must have the shape of mu'),
            ((mu, logvar), dict(z=mu), 'not a draw from this mu and logvar'),
            ((mu, logvar), dict(z=z[::-1].copy()), 'not a draw from this'),
            ((mu, logvar), dict(dtype=torch.float16), 'dtype must be'),
            ((mu, logvar), dict(device='nowhere'), 'device must be'),
            ((mu, logvar), dict(chunk=0), 'chunk must be >= 1'),
            ((mu, logvar), dict(tc_settings=[('n_inits', 1)]), 'a dict'),
            ((mu, logvar), dict(tc_settings={'seed': 1}),
             'sets these itself'),
            ((mu, logvar), dict(tc_settings={'max_component': 3}),
             'does not have'),
            ((mu, logvar), dict(tc_settings={'max_components': 0}),
             'max_components must be >= 1'),
            ((mu, logvar), dict(tc_settings={'init_type': 'kmean'}),
             'init_type not known'),
            ((mu[:6], logvar[:6]), {}, 'smallest training fold')):
        with pytest.raises(ValueError, match=match):
            latent_information(*args, **kwargs)
    with pytest.raises(TypeError, match='chunk must be an integer'):
        latent_information(mu, logvar, chunk=1.5)
    # the stand-in is what the function calls: with valid inputs it is reached
    with pytest.raises(AssertionError, match='per-latent pass ran'):
        latent_information(mu, logvar, z=z, tc_settings=_TINY_TC)


def test_latent_information_warns_at_component_limit(monkeypatch):
    # a fit that selects the largest number of components tried says so, at
    # the caller's line; a smaller k, or a fixed number of components, does
    # not
    mu, logvar, z, _ = _toy_encoder(300, 5)
    monkeypatch.setattr(latent, 'estimate', _RecordedEstimate(k=80))
    with pytest.warns(RuntimeWarning,
                      match='largest number of components') as record:
        latent.latent_information(mu, logvar, z=z)
    assert record[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        latent.latent_information(
            mu, logvar, z=z, tc_settings=dict(fixed_components_number=80))
        monkeypatch.setattr(latent, 'estimate', _RecordedEstimate(k=79))
        latent.latent_information(mu, logvar, z=z)


def test_latent_information_warns_on_impossible_values(monkeypatch):
    # an I_j below zero or above KL_j by more than three standard errors
    # draws the warning, naming the latents; values inside the band do not
    kl = torch.ones(3, dtype=torch.float64)
    se = torch.full((3,), 0.01, dtype=torch.float64)
    with pytest.warns(RuntimeWarning) as record:
        latent._warn_if_inconsistent(
            kl, se, torch.tensor([-0.2, 0.99, 1.2], dtype=torch.float64), se)
    message = str(record[0].message)
    assert 'negative for latent(s) [0]' in message
    assert 'exceeds KL_j for latent(s) [2]' in message
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        latent._warn_if_inconsistent(
            kl, se, torch.tensor([0.0, 0.99, 1.02], dtype=torch.float64), se)
    # through the function, at the caller's line: a z that has the second
    # moment of a draw but always lies one standard deviation outward of
    # its mean, which makes each latent look more informative than KL_j
    mu, logvar, _, _ = _toy_encoder(2000, 6)
    not_a_draw = mu + np.sign(mu + 1e-300) * np.exp(0.5 * logvar)
    monkeypatch.setattr(latent, 'estimate', _RecordedEstimate())
    with pytest.warns(RuntimeWarning, match='exceeds KL_j') as record:
        latent.latent_information(mu, logvar, z=not_a_draw)
    assert record[0].filename == __file__
