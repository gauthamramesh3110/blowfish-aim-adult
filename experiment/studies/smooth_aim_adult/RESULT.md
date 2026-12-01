# Full Adult AIM smoothing experiment

**Completed: 60/60 full Adult fits**, including full-size synthetic tables. See PROTOCOL.md for the design fixed before fitting.

**Neither tested smoothing variant improved ordinary Haney on overall cell error or age-range RMSE at any tested budget. The synthetic-pilot benefit did not transfer to this integrated Adult setup.**

All methods model all 14 encoded attributes and 32,561 records. Every comparison uses the same bounded product policy: age theta=1 five-year bin, all other attribute graphs complete. This is not the policy with thresholds on all six ordered attributes used in the rectangle study.

Haney is the existing adaptive baseline. The three curvature arms share the same public age-smoothness prior. Smooth3 and smooth5 replace age-containing measurements; other measurements remain Haney. No real Adult histogram was used to choose the prior or width.

## Primary budget: rho=.01

| Method | Three-way cell L1 / N | Age range RMSE (records) | Age cell RMSE (records) | Age three-way L1 / N |
|---|---:|---:|---:|---:|
| haney | 0.15241 | 34.94 | 32.53 | 0.19654 |
| haney_curvature | 0.17518 | 141.68 | 154.13 | 0.22139 |
| smooth3_curvature | 0.17364 | 303.03 | 259.21 | 0.21919 |
| smooth5_curvature | 0.16811 | 288.11 | 260.55 | 0.21021 |

## Primary paired comparisons

Five matched seeds. Ratios below 1 favor width-5 smoothing. Intervals are paired t intervals for the mean difference, not ratio intervals. Holm correction covers the four comparisons below. With five seeds, distributional assumptions and power are limited.

| Baseline | Outcome | Ratio of means | Mean difference [95% interval] | Holm p |
|---|---|---:|---:|---:|
| haney_curvature | cell_error | 0.960 | -0.0071 [-0.0213, 0.0072] | 0.2397 |
| haney_curvature | age_range_rmse | 2.034 | 146.4366 [108.2773, 184.5959] | 0.001318 |
| haney | cell_error | 1.103 | 0.0157 [0.0049, 0.0265] | 0.03145 |
| haney | age_range_rmse | 8.246 | 253.1737 [225.2369, 281.1105] | 5.926e-05 |

## Interpretation

The width-5 arm did not meet the descriptive target of at least 10% lower age-range RMSE with no more than 5% higher general cell error versus both Haney baselines at rho=.01.
The public curvature preference and PGM constraints are part of the estimator. Any benefit must be assessed against regularized Haney as well as vanilla Haney. Lower sensitivity alone is not evidence of better synthesis.

## All budgets

| Rho | Method | Cell L1 / N | Age range RMSE | Age cell RMSE | Mean rounds | Mean seconds |
|---:|---|---:|---:|---:|---:|---:|
| 0.01 | haney | 0.15241 | 34.94 | 32.53 | 23.0 | 884 |
| 0.01 | haney_curvature | 0.17518 | 141.68 | 154.13 | 12.6 | 352 |
| 0.01 | smooth3_curvature | 0.17364 | 303.03 | 259.21 | 13.6 | 387 |
| 0.01 | smooth5_curvature | 0.16811 | 288.11 | 260.55 | 14.4 | 415 |
| 0.0025 | haney | 0.20897 | 72.20 | 75.02 | 15.8 | 310 |
| 0.0025 | haney_curvature | 0.23178 | 197.76 | 200.37 | 11.8 | 449 |
| 0.0025 | smooth3_curvature | 0.23664 | 408.51 | 301.28 | 11.2 | 414 |
| 0.0025 | smooth5_curvature | 0.23159 | 419.31 | 316.09 | 10.8 | 406 |
| 0.04 | haney | 0.11237 | 13.31 | 13.45 | 28.4 | 820 |
| 0.04 | haney_curvature | 0.12963 | 90.33 | 104.40 | 16.4 | 378 |
| 0.04 | smooth3_curvature | 0.12984 | 195.54 | 196.09 | 20.0 | 473 |
| 0.04 | smooth5_curvature | 0.13310 | 222.50 | 225.43 | 17.6 | 388 |

## Sampling check at rho=.01

One independently sampled 32,561-row table per fitted model. These errors include sampling noise; the primary comparison above evaluates the fitted distribution.

| Method | Sampled cell L1 / N | Sampled age range RMSE |
|---|---:|---:|
| haney | 0.16173 | 74.84 |
| haney_curvature | 0.18369 | 163.91 |
| smooth3_curvature | 0.18233 | 312.81 |
| smooth5_curvature | 0.17908 | 298.74 |


## Longer-fit audit (postprocessing only)

For rho=.01, seed 10, the saved noisy measurements were reconstructed and verified against the stored fit. Each model was then optimized for 5,000 additional final iterations. This collects no new measurements and does not replace the fixed-iteration benchmark above.

| Method | Objective decrease | Change in cell error | Change in age-range RMSE |
|---|---:|---:|---:|
| haney | 0.068% | +0.566% | +0.040% |
| haney_curvature | 0.018% | +0.184% | +0.031% |
| smooth3_curvature | 0.051% | +0.279% | +2.195% |
| smooth5_curvature | 0.056% | +0.329% | +1.016% |

Each audited objective changed by less than 1% and each primary error by less than 5%. This is a limited numerical check, not a proof of convergence for all runs.

## Exploratory prior-mismatch diagnostic

Real curvature RMS on age x marital.status x income was 207.1, versus prior scale 27.2 (7.6 times as large). This is consistent with over-smoothing of conditional age distributions. It does not isolate that effect from changes in selection, annealing or fitting. All 21 candidate-clique diagnostics are saved in results/curvature_diagnostic.json; none were used for tuning.

## Limits and files

One real dataset, five independent privacy-noise seeds, one public binning/policy/prior design. Results do not establish a general smoothness assumption, an optimal prior, or a novel mechanism. Selection uses a local linear covariance surrogate that omits unknown bias; PGM may behave differently.

All 364 tables are evaluation queries, not independent experimental replicates. No private-data-driven hyperparameter selection is included. Each run has its stated rho guarantee; multiple experimental releases from the same dataset would compose if treated as actual private releases.

- results/cases/: source/data hashes, budget ledgers, selections, all table errors, fitted and sampled metrics.
- results/analysis.json: matched-seed summaries, all exploratory contrasts and primary adjusted tests.
- results/checks.json and public_predictions.json: implementation checks and pre-fit public noise predictions.
- models/: compressed fitted potentials, without constructing the full joint domain.
- synthetic/: compressed encoded synthetic CSVs, with all 14 attributes. Numeric values are public bin/category codes, not original-unit ages.

Run fitting and convergence checks in Ubuntu, then artifact verification and analysis on Windows, from the repository root:

```
tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.smooth_aim_adult.run --predict
tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.smooth_aim_adult.run --sweep --workers 4
tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.smooth_aim_adult.convergence_all
.venv/Scripts/python.exe -B -m experiment.studies.smooth_aim_adult.audit_artifacts
.venv/Scripts/python.exe -B -m experiment.studies.smooth_aim_adult.analyze
```

Checks passed for exact product-edge sensitivity, padding, curvature, JAX operators/adjoints, regularized covariance, tiny-domain fitting, sampling, and full-run budget/finite-output validation. Source hashes and all 60 output pairs were verified.

Authoring resource: Kassis, Agarwal, He, Patel and Brueckner (2026), Scientific Agent Skills, https://doi.org/10.48550/arXiv.2609.00065. This reference records research-skill assistance, not evidence for utility.
