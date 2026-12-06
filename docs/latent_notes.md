# Notes on `latent_information`

Guidance on using `gmm_mi_torch.latent_information`: what it computes, what
it needs, how many samples, the accuracy of each term, and checks a user
can make. It answers the question of how much information about the data
the latents of a variational autoencoder (VAE) hold, latent by latent and
in total, for instance to compare models trained with different numbers of
latents.

```python
from gmm_mi_torch import latent_information

result = latent_information(mu, logvar, device='cuda')
result.kl             # per latent: mean KL from the prior
result.information    # per latent: I(x; z_j)
result.tc             # total correlation of the latents
result.total          # I(x; z)
```

## What is computed

The encoder distribution is taken to be
q(z|x) = N(mu(x), diag(exp(logvar(x)))), one Gaussian per sample x with a
diagonal covariance, and the prior N(0, I). From `mu` and `logvar` on N
samples, and one draw z from q(z|x) per sample, the function returns, in
nats:

- `kl`: for each latent j, the mean over the data of
  KL[q(z_j|x) || N(0, 1)] = (mu_j^2 + exp(logvar_j) - logvar_j - 1) / 2.
  It is exact given the encoder outputs. It equals
  I(x; z_j) + KL[q(z_j) || N(0, 1)], with q(z_j) the distribution of the
  latent over the whole data set, so it is an upper limit on I(x; z_j).
- `information`: I(x; z_j), the mean of log q(z_j|x) - log q(z_j) at the
  draws. q(z_j) is not known in closed form and is taken as the
  equal-weight mixture of the N encoder Gaussians.
- `information_loo`: the same with each draw's own Gaussian left out of the
  mixture (leave-one-out).
- `tc`: the total correlation of the drawn latents,
  KL[q(z) || prod_j q(z_j)], from `estimate(z, 'TC', ...)`. With a single
  latent it is 0 and no fit is made.
- `total`: the sum of `information` minus `tc`. This is I(x; z), the
  information all the latents together hold about the data: because the
  encoder factorises over the latents for a given x,
  I(x; z) = sum_j I(x; z_j) - TC.

`kl_se` and `information_se` are standard errors over the samples;
`tc_std` is the bootstrap standard deviation of `estimate`. `total_se`
combines the standard error of the sum of `information` with `tc_std` as
if the two were independent.

## Inputs

`mu` and `logvar` are the encoder's outputs, one row per sample and one
column per latent, on data held out from training, so that the result
describes the model on data it has not fitted. If they were not saved
during training, run the encoder of the saved model on those inputs.

`logvar` is the logarithm of the variance, not of the standard deviation.
The function cannot tell: with the draw made here, every term is computed
consistently for whatever encoder `logvar` describes, and no warning
follows. The first check below is the test for it.

`z` must be drawn from q(z|x), one draw per sample. The means `mu` will not
do: they are spread more narrowly than the draws, and the identity for
I(x; z) holds for draws. If the training run saved its draws, pass them;
the function checks that they belong to the `mu` and `logvar` given, and
raises a ValueError otherwise. Without `z`, a draw is made from `seed`, on
the CPU, so that it is the same on every device.

Only `kl` uses the prior. `information`, `tc` and `total` depend on the
encoder and the data alone.

## The per-latent information, and how many samples it needs

`information` is the estimate to use, and `kl` is its upper limit. It is
biased low: its mean over data sets is I(x; z_j) minus a KL divergence, and
no value can exceed log N. A latent that holds I nats has an encoder
distribution narrower than the latent's overall spread by a factor of about
exp(-I), so the mixture needs many more than exp(I) samples to describe
q(z_j).

On a toy encoder with independent Gaussian latents the bias was close to
exp(I)/N while that is small. `information` minus the true value, for
latents holding I nats, with the standard error of `information` in the
last column:

| N | I = 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | standard error |
|---|---|---|---|---|---|---|---|---|---|
| 1,000 | -0.02 | -0.06 | -0.04 | -0.13 | | | | | 0.03 |
| 10,000 | -0.01 | -0.01 | -0.01 | -0.01 | -0.04 | -0.11 | -0.24 | -0.56 | 0.01 |
| 30,000 | 0.00 | 0.01 | 0.00 | -0.01 | -0.01 | -0.04 | -0.09 | -0.22 | 0.006 |
| 100,000 | 0.00 | 0.00 | 0.00 | -0.01 | | | | | 0.003 |

(One data set per entry, except that at N = 10,000 and 30,000 the entries
for 5 nats and above are means of three.) Choose N so that exp(I)/N is
below the accuracy needed for the most informative latent: at N = 100,000
it is 0.0015 for 5 nats, 0.01 for 7 and 0.08 for 9. A trained model's
latents can have sharper structure than this toy's, which needs more
samples still.

`information_loo` errs the other way: with the draw's own Gaussian left
out, the mixture is an unbiased estimate of q(z_j) at a draw it does not
contain, and by Jensen's inequality the value is biased high. Its excess
comes from the few draws that lie far from every other sample's Gaussian,
so it is erratic, and its scatter is far larger than `information_se`. On
the same toy, for the 5-nat latent, it stood above the true value by 4.7
nats at N = 1,000, 0.04 at 10,000, 0.20 at 30,000 and 0.02 at 100,000,
each from one data set. Where `information_loo` agrees with `information`
to within the accuracy needed, both can be trusted. Where it stands above,
that is a caution and not a failure: judge `information` by the rule above
and by `kl`.

The cost of these terms grows as n_latents x N^2, at float64 whatever
`dtype` is, in blocks of `chunk` draws; about three working arrays of
8 x chunk x N bytes are alive at once. Four latents at N = 100,000 took
210 s on 12 CPU threads, and five at N = 30,000 took 4 s on an NVIDIA GB10
GPU against 15 s on its CPU.

A RuntimeWarning is issued if `information` is negative, or exceeds `kl`,
by more than three standard errors for any latent. It guards against a
supplied `z` that passes the check on its second moment without being a
draw. It does not detect a `logvar` in another convention.

## The total correlation

This is the only term that uses a mixture fit, the least accurate, and for
several latents usually the slowest. The function calls
`estimate(z, 'TC', ...)` first, so that a wrong setting fails before the
per-latent terms are computed; errors and warnings from the fit are
`estimate`'s own and call the latents `X`. Three settings differ from
`estimate`'s defaults:

- `preprocess='gaussianise'`: each latent is mapped to a Gaussian through
  its ranks, which leaves the total correlation unchanged and makes the
  density easier to fit.
- `init_type='randomized_kmeans'`: with `estimate`'s default
  initialisation and many samples the fits can stop at their starting
  point and return too small a value with no warning
  ([estimate_notes.md](estimate_notes.md), "Initialisation").
- `max_components=80`: weak dependence carried by thin, curved structure
  needs tens of components. A RuntimeWarning is issued when the fit selects
  the largest number tried; rerun with a larger one. With this many
  components tried, `estimate` usually also warns that some fits did not
  converge within `max_iter` (211 of 480 in a test on Gaussian latents at
  N = 30,000); those are fits with more components than the data need,
  and the warning can be left.

`tc_settings` passes any other argument of `estimate`, for instance
`n_chunk` to bound the memory of the fit on a GPU at large N
([estimate_notes.md](estimate_notes.md), "Chunking and memory").

Measured accuracy, on synthetic mixtures with a known total correlation of
0.15 to 0.27 nats in 5 to 7 variables, with these settings at float32:

| dependence carried by | `max_components` | N | estimate minus true value | bootstrap deviation |
|---|---|---|---|---|
| broad structure | 40 | 100,000 and 300,000 | -0.003 to +0.004 (15 fits) | 0.002 to 0.003 |
| broad structure | 80 | 100,000 | +0.003 (1 fit) | 0.004 |
| a thin filament holding about 5 per cent of the samples | 40 | 100,000 and 300,000 | -0.022 to +0.004 (15 fits) | 0.003 to 0.005 |
| the same | 80 | 100,000 | -0.009, -0.018, -0.025 (3 fits) | 0.003 to 0.006 |

On thin structure the estimate is low by up to about 0.025 nats, several
times the bootstrap deviation, so `tc_std`, and with it `total_se`, does
not cover that deficit. For independent latents the returned value is
small and positive, about d(d - 1)/(2N) for d latents, because it is the
mean over bootstrap resamples.

The fits with `max_components=80` took 460 to 710 s at N = 100,000 for 5
to 7 variables on an NVIDIA GB10 GPU at float32, and the whole call took
183 s at N = 30,000 for five latents.

## Checks a user can make

- The sum of `kl` equals the KL term of the training loss per sample,
  without any weight applied to it in training, evaluated on the same
  data. This is the check that `logvar` is the logarithm of the variance.
- `information` does not exceed `kl`, beyond their standard errors.
- `information` for latent j is at least the mutual information between
  the drawn z_j and any quantity computed from the data. A mutual
  information computed from the means mu_j can exceed it.
- `tc` is at least the sum of the pairwise mutual informations between
  drawn latents along any tree that joins all of them.
- `total` is at most the sum of `kl`.

## Limits

- The encoder must be a Gaussian with diagonal covariance. `kl` also
  assumes the prior N(0, I).
- One draw per sample is used; another draw changes the results at the
  level of their standard errors.
- `total_se` is statistical. It does not include the low bias of
  `information` at too small an N, or the deficit of the total-correlation
  fit on thin structure, and it treats its two terms as independent.
