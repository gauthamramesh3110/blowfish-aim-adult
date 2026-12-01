# Adult AIM: complete main-budget comparison

All 20 fits at rho=.01 are complete: four methods x five matched seeds. The full experiment has 60 fits; all three budgets are now complete; see RESULT.md.

**The earlier smooth-population benefit did not transfer to this full Adult setup.**

All 14 encoded attributes and 32,561 records are modeled under the same age-threshold product policy. The three regularized methods share the same fixed public curvature prior.

| Method | Mean three-way cell error | Age-range RMSE (records) |
|---|---:|---:|
| haney | 15.24% | 34.94 |
| haney_curvature | 17.52% | 141.68 |
| smooth3_curvature | 17.36% | 303.03 |
| smooth5_curvature | 16.81% | 288.11 |

The cell error is normalized L1 over all 364 three-way tables, not a classification error. Lower is better for both columns. These errors evaluate the fitted distributions; sampled-table error is saved separately.

| Width-5 comparison | Outcome | Ratio | Paired mean difference [95% interval] | Holm p |
|---|---|---:|---:|---:|
| vs haney_curvature | cell_error | 0.960 | -0.0071 [-0.0213, 0.0072] | 0.2397 |
| vs haney_curvature | age_range_rmse | 2.034 | 146.4366 [108.2773, 184.5959] | 0.001318 |
| vs haney | cell_error | 1.103 | 0.0157 [0.0049, 0.0265] | 0.03145 |
| vs haney | age_range_rmse | 8.246 | 253.1737 [225.2369, 281.1105] | 5.926e-05 |

Five independent privacy-noise seeds are the units of comparison. Intervals are paired t intervals; four primary tests use Holm correction. One dataset and five seeds limit generalization.

The added prior itself worsened the ordinary Haney result, so this is not a clean failure of every possible smoothing estimator. The result concerns the specified kernel/prior/selection design. Hyperparameters were not retuned using Adult outcomes. See PROTOCOL.md and IMPLEMENTATION.md.

The full report and budget replications are saved as RESULT.md and results/analysis.json.

Research-skill acknowledgment: Kassis et al. (2026), Scientific Agent Skills, https://doi.org/10.48550/arXiv.2609.00065.
