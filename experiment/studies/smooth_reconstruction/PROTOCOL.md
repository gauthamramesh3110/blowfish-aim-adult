# Smooth measurements versus regularized Haney reconstruction

Protocol fixed 2026-11-30 before executing this study. This is a small exploratory
screen, not an AIM study or a novelty claim.

## Question
Can biased reconstruction make width-3 or width-5 smooth measurements more
accurate than equally regularized Haney measurements, at the same threshold
Blowfish policy and Gaussian zCDP budget?

## Fixed design
- Primary public grid: 17 bins, matching the previous analytical calculation.
  Replication grid: 16 bins, matching current Adult age encoding. Theta is in
  bins, not years.
- Public totals: 100, 1,000, 10,000. Rho: .0025, .01, .04. Theta: 1, 2, 3.
- Measurements: ordinary counts (bounded-DP reference, also valid Blowfish),
  repository Haney transform, padded convolution with [.25,.5,.25], and padded
  convolution with [.0625,.25,.375,.25,.0625]. Enumerate all protected column
  differences to obtain exact L2 sensitivity. Noise SD = sensitivity/sqrt(2 rho).
- Synthetic families: smooth single broad peaks, separated broad modes, and
  isolated spikes. Independently generate 24 tuning and 48 test shapes per
  family using seeds 2026113001 and 2026113002. Largest-remainder rounding makes
  integer histograms with the exact public total. Save every fixture.
- Every method receives the same reconstruction menu: no regularization,
  shrinkage toward a uniform histogram, first-difference regularization, and
  second-difference regularization. Use 49 log-spaced strengths from 1e-6 to 1e6,
  with each penalty normalized to the information-matrix trace. The public sum
  is imposed exactly, including in the Haney baseline. Fit the actual measurement
  operator; do not interpret blurred values as ordinary counts.
- Choose settings using expected Gaussian MSE on tuning shapes only. Primary:
  one choice pooled across all three families. Secondary: family-specific choices
  assuming the family is public. Select smoothing width using tuning scores too.
  Freeze choices before test evaluation. The same choices cannot be learned from
  a private target histogram for free.
- Primary outcomes: RMSE over original cells and over all contiguous intervals,
  separately. Both are sqrt(mean expected squared error), normalized by public N.
  Compute exact squared bias plus noise variance for these linear estimators;
  there is no Monte Carlo error in these outcomes. This RMSE aggregation differs
  from the previous mean-per-query-SD benchmark, reproduced separately.
- Pair methods on identical test histograms. Report test-family ratios and pooled
  ratios, plus pointwise 95% paired bootstrap intervals over shapes (1,000
  resamples). These are exploratory, not simultaneous significance tests; the
  experimental unit is the histogram, not each query.
- Secondary validity check: for the 17-bin theta=1 grid at all N/rho settings,
  project frozen reconstructions onto the nonnegative simplex. Use the first 8
  test histograms per family and 512 independent Gaussian draws per histogram,
  with common random numbers across methods. Report cell and range RMSE. This is
  projection after linear fitting, not a constrained-likelihood optimizer.

## Checks and decision
Verify sensitivity values, noiseless recovery, the known-total constraint,
Gaussian covariance against simulation, simplex feasibility, and reproduce the
previous 17-bin unbiased calculation. Assert all saved values are finite.

A candidate for further work needs a held-out RMSE ratio <= .90 versus tuned
Haney in a stated family for theta=1 at two or more rho values for N=1,000,
with the benefit retained after nonnegativity projection. This rule identifies
a narrow follow-up; it does not establish general superiority or justify AIM
integration. Report every condition, including failures and harms on spikes.
If no candidate qualifies, stop this kernel/reconstruction direction here.

The primary screen permits negative linear estimates; the secondary screen
checks valid histograms. Neither screen is a Private-PGM fit or synthetic-data
release. No production mechanism files are changed.

## Reproduce
From the repository root on Windows:

```
.venv/Scripts/python.exe -B -m experiment.studies.smooth_reconstruction.run --check
.venv/Scripts/python.exe -B -m experiment.studies.smooth_reconstruction.run
```

JSON is the sole saved numerical result format. The runner records Python,
NumPy and SciPy versions and source hashes. Existing unrelated work is preserved.

## Authoring resource
Codex used experimental-design, scientific-critical-thinking and
statistical-analysis guidance from Kassis, T., Agarwal, V., He, Y., Patel, D.,
and Brueckner, A. M. (2026), *Scientific Agent Skills: A Library of Procedural
Knowledge for Research Agents*, https://doi.org/10.48550/arXiv.2609.00065.
This resource is not evidence for either privacy mechanism.
