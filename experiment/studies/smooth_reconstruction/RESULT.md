# Smooth reconstruction screen

Completed 2026-11-30. **A narrow positive result for populations known to be smooth; a negative result for a general-purpose replacement.**

At the reference setting (17 bins, N=1,000, theta=1, rho=.01), width-5 smoothing plus curvature regularization reduced cell RMSE by 24% and range RMSE by 14% relative to equally regularized Haney measurements. Settings were chosen using separate synthetic tuning histograms. After nonnegativity projection, the estimated reductions were 19% and 11%.

This advantage required tuning for the public smooth-population family. Tuning once across smooth, multimodal and spiky populations made smoothing much worse than Haney. Sharp spikes were especially harmful even with family-specific tuning.

## What was actually run

- 54 measurement settings: 2 bin grids x 3 public totals x 3 theta values x 3 rho values.
- 24 tuning and 48 held-out histograms per population family and bin grid. The same shapes are reused across budget conditions, so those conditions are not independent replications.
- Four measurement arms: counts, Haney, width-3 smoothing and width-5 smoothing. Width and reconstruction settings are chosen from tuning data only.
- Identical quadratic reconstruction menus for every arm; the known public total is enforced in Haney too. Every release uses exactly the same rho within a comparison.
- Exact Gaussian bias-plus-variance risk for the linear reconstructions (756 summary rows), plus 108 nonnegative projection checks using 8 test histograms and 512 noise draws per histogram.

## How to read the results

A ratio of 0.76 means 24% lower RMSE; 3.96 means roughly four times the error. These are errors on the original unsmoothed cells/ranges. The RMSE aggregation differs from the older mean-per-query-standard-deviation calculation, which is reproduced in the saved benchmark.

**Family-specific tuning** uses public synthetic examples of the same family, never the held-out target. **Pooled tuning** uses one setting chosen from an equal mix of all three families. Learning a private target's family or choosing settings using its true histogram would require additional privacy analysis.

## Reference setting: 17 bins, N=1,000, theta=1, rho=.01

| Tuning | Test family | Cell RMSE ratio | Range RMSE ratio |
|---|---|---:|---:|
| pooled | smooth | 1.874 | 1.570 |
| pooled | multimodal | 1.879 | 1.574 |
| pooled | spiky | 4.331 | 3.280 |
| pooled | pooled | 2.957 | 2.299 |
| smooth | smooth | 0.757 | 0.865 |
| multimodal | multimodal | 0.964 | 1.032 |
| spiky | spiky | 3.961 | 3.003 |

## Prespecified follow-up screen

These narrow settings met the >=10% held-out linear RMSE improvement rule at >=2 budgets, with improvement retained after projection:
- smooth, cells, smooth tuning; rho=[0.0025, 0.01, 0.04]
- smooth, ranges, smooth tuning; rho=[0.0025, 0.01, 0.04]
This is a screen for a focused replication, not evidence of general superiority or a reason to integrate into AIM yet.

## Complete numerical results

results/full.json contains all grids, fixtures, chosen settings, per-histogram risks, bias/variance decomposition, paired shape-bootstrap intervals, and projection diagnostics.
Intervals are pointwise and exploratory; queries within a histogram are not independent replicates.
Family-specific tuning assumes a public family label. The linear screen permits negative estimates; projected results are valid nonnegative histograms with the known total.
This tests the stated kernels and three quadratic penalties. It does not rule out other kernels, nonlinear estimators, or data-dependent methods with proper privacy accounting.

Authoring guidance: Kassis et al. (2026), Scientific Agent Skills, https://doi.org/10.48550/arXiv.2609.00065.

## Nonnegative histograms: reference setting

Each method is tuned for its own family on separate examples, then its linear answer is projected onto the same nonnegative simplex. This diagnostic has only 8 independent test histograms per family; its 512 noise draws are not 512 independent populations.

| Test family | Cell RMSE ratio | Range RMSE ratio |
|---|---:|---:|
| smooth | 0.812 | 0.885 |
| multimodal | 1.079 | 1.103 |
| spiky | 3.838 | 3.705 |

## Smooth family across theta and bin grids

N=1,000 and rho=.01; family-specific tuning. Brackets are pointwise 95% paired bootstrap intervals over the 48 held-out shapes. They are exploratory, with no multiple-comparison claim.

| Bins | Theta | Cell ratio [interval] | Range ratio [interval] |
|---:|---:|---:|---:|
| 17 | 1 | 0.757 [0.731, 0.784] | 0.865 [0.849, 0.880] |
| 17 | 2 | 0.818 [0.791, 0.848] | 0.927 [0.911, 0.942] |
| 17 | 3 | 0.798 [0.783, 0.814] | 0.851 [0.834, 0.866] |
| 16 | 1 | 0.764 [0.758, 0.770] | 0.844 [0.836, 0.851] |
| 16 | 2 | 0.836 [0.822, 0.851] | 0.909 [0.902, 0.916] |
| 16 | 3 | 0.804 [0.796, 0.813] | 0.845 [0.837, 0.853] |

## Budget replication at theta=1, N=1,000, 17 bins

Smooth-family tuning and testing. Projection is a separate nonlinear check using the frozen settings.

| Rho | Linear cell ratio | Linear range ratio | Projected cell ratio | Projected range ratio |
|---:|---:|---:|---:|---:|
| 0.0025 | 0.800 | 0.895 | 0.845 | 0.929 |
| 0.01 | 0.757 | 0.865 | 0.812 | 0.885 |
| 0.04 | 0.762 | 0.832 | 0.723 | 0.857 |

## Absolute error and selected reconstruction

For the smooth-family reference case, count-scale cell RMSE was 3.048 for Haney and 2.307 for smoothing; range RMSE was 5.500 versus 4.757. Both chose second-difference regularization. The smoothing width was 5 in both cases. Width-3 alone gave cell RMSE 2.824 and range RMSE 6.442, so the favorable result should not be attributed to every smoothing kernel.

## Interpretation and next step

Regularization prevents noisy fine detail from dominating reconstruction. On these broad, smooth shapes, width-5 measurements plus that bias outweighed the information lost by blurring. On spikes, this trade-off failed. The result is about biased estimation, not sensitivity alone.

The prespecified smooth-family follow-up threshold was met at all three budgets. A justified next step is an independent 1-D confirmation using smooth populations outside this generator, with frozen tuning, more projected test histograms, and equally tuned Haney. Adult age can be an additional held-out example. Decide where a smoothness assumption is defensible before using it.

Do not integrate into AIM yet. This study does not test multivariate dependence, private family/width selection, adaptive candidate selection, PGM fitting, or synthetic sampling. The pooled result argues against replacing AIM's measurements generally.

## Verification

Checks passed for exact protected-edge sensitivity, noiseless recovery, the public-total constraint, covariance, simplex feasibility, finite outputs and reproduction of the previous unbiased benchmark. Saved source hashes match. A separate 50,000-draw audit per arm agreed with the biased risk formula within 0.05% for each workload; see results/audit.json.

## Files and reproduction

- PROTOCOL.md: decisions fixed before running.
- run.py: fixture generation, measurements, tuning, exact risks and projection experiment.
- analyze.py: saved-result audit and this expanded report.
- results/full.json: all numerical results and public fixtures.

Run the two commands in PROTOCOL.md, then:

```
.venv/Scripts/python.exe -B -m experiment.studies.smooth_reconstruction.analyze
```
