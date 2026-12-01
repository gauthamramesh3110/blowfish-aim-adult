# Age-only theta=1 distance-threshold results

User-selected policy: theta=1 encoded age bin on both Adult and Diabetes; all other attributes have complete coordinate graphs. Adjacent encoded bins are protected substitutions. Theta is not measured in years.

This figure uses the same six-panel layout and graph3/standard3 settings as the preceding graph-only partition experiment. It replaces partition-count MAE with age-range MAE. All 30 new threshold-policy fits completed, and the 30 existing matched standard-DP fits were reused after verifying source/data hashes, settings, age-bin encodings, true histograms and seed/budget grid. DP results are the exact same fitted observations as in the partition comparison, not independent new fits.

The original optimized_aim.run(optimized=False,three_way=True), policy.graph and pgm.fit are unchanged. No custom marginal oracle, covariance optimization, exact range totals or group constraints are used. Fitting receives noisy observations and bounded-public N. Settings: ten rounds, 1000 iterations per fit, 5000 final, two-way plus three-way candidates <=256 cells, 32 MiB model cap, 30/10/60 budget split. Full datasets; rho .0025,.01,.04 and five paired seeds10-14.

Adult keeps the same 17 age cells as the partition experiment: 15-17,18-19,20-24,...,90-94. Diabetes keeps its 13 bands18-24,25-29,...,75-79,80+. Therefore theta=1 denotes neighboring bin indices, not a fixed number of chronological years. The Adult split at18 is retained to keep comparisons matched across the two policy experiments.

## Metric definitions

- Age-range MAE: uniform average absolute count error across every contiguous age-bin interval (153 Adult queries and91 Diabetes queries), including single-bin queries and the full-domain query. N is public, so the full-domain error is roundoff. Queries, rather than range-width strata, receive equal weight.
- Fine age-histogram MAE: mean absolute count error across individual encoded age bins; this equals the width-one range-query mean.
- Age-containing three-way error: mean of sum(abs(fitted-truth))/N over all three-way tables containing age (78 Adult tables,210 Diabetes tables).
- All-three-way normalized L1 and multi-bin-only range MAE are supplementary. No sampled synthetic records are evaluated.

## Mean fitted-model errors

Means over five algorithm seeds; lower is better. Count errors are in records.

| Dataset | rho | Arm | Age-range MAE | Fine-age MAE | Age-three-way L1 | All-three-way L1 |
|---|---:|---|---:|---:|---:|---:|
| Adult | 0.0025 | Standard DP | 130.6118 | 60.2530 | 0.239041 | 0.189964 |
| Adult | 0.0025 | Threshold graph (theta=1) | 47.0433 | 45.8029 | 0.244900 | 0.193466 |
| Adult | 0.01 | Standard DP | 71.6574 | 33.8671 | 0.207785 | 0.157159 |
| Adult | 0.01 | Threshold graph (theta=1) | 24.9156 | 26.8898 | 0.214849 | 0.161439 |
| Adult | 0.04 | Standard DP | 55.1214 | 21.2723 | 0.153422 | 0.121109 |
| Adult | 0.04 | Threshold graph (theta=1) | 12.4181 | 11.7296 | 0.152226 | 0.120365 |
| Diabetes | 0.0025 | Standard DP | 106.1814 | 74.8488 | 0.089823 | 0.065923 |
| Diabetes | 0.0025 | Threshold graph (theta=1) | 54.3350 | 54.9259 | 0.090080 | 0.066918 |
| Diabetes | 0.01 | Standard DP | 69.2184 | 42.7014 | 0.088072 | 0.062022 |
| Diabetes | 0.01 | Threshold graph (theta=1) | 29.9106 | 31.0141 | 0.090390 | 0.061852 |
| Diabetes | 0.04 | Standard DP | 32.4620 | 19.8213 | 0.079591 | 0.061896 |
| Diabetes | 0.04 | Threshold graph (theta=1) | 13.1772 | 13.2438 | 0.079606 | 0.061921 |

## Paired contrasts

Threshold minus DP; negative favors threshold. Descriptive 95% Student t intervals use the five paired algorithm seeds, without multiplicity adjustment. Intervals and marginal cells are correlated readouts and are not additional independent replicates. Similar means or intervals including zero do not prove equivalence.

| Dataset | rho | Metric | Ratio of means | Mean difference | 95% interval | Seeds favoring threshold |
|---|---:|---|---:|---:|---|---:|
| Adult | 0.0025 | age_range_mae_records | 0.3602 | -83.568554 | [-122.333774, -44.803334] | 5/5 |
| Adult | 0.0025 | age_histogram_mae_records | 0.7602 | -14.450084 | [-29.598960, +0.698793] | 5/5 |
| Adult | 0.0025 | three_way_age_l1 | 1.0245 | +0.005859 | [-0.001322, +0.013039] | 1/5 |
| Adult | 0.0025 | three_way_all_l1 | 1.0184 | +0.003503 | [-0.003618, +0.010623] | 1/5 |
| Adult | 0.0025 | age_range_multi_bin_mae_records | 0.3386 | -92.208363 | [-137.519984, -46.896741] | 5/5 |
| Adult | 0.01 | age_range_mae_records | 0.3477 | -46.741757 | [-71.401991, -22.081523] | 5/5 |
| Adult | 0.01 | age_histogram_mae_records | 0.7940 | -6.977294 | [-13.044756, -0.909832] | 4/5 |
| Adult | 0.01 | three_way_age_l1 | 1.0340 | +0.007064 | [-0.004560, +0.018689] | 1/5 |
| Adult | 0.01 | three_way_all_l1 | 1.0272 | +0.004279 | [-0.003541, +0.012100] | 1/5 |
| Adult | 0.01 | age_range_multi_bin_mae_records | 0.3230 | -51.712315 | [-79.399635, -24.024995] | 5/5 |
| Adult | 0.04 | age_range_mae_records | 0.2253 | -42.703283 | [-64.796435, -20.610131] | 5/5 |
| Adult | 0.04 | age_histogram_mae_records | 0.5514 | -9.542683 | [-16.316436, -2.768930] | 5/5 |
| Adult | 0.04 | three_way_age_l1 | 0.9922 | -0.001197 | [-0.002457, +0.000064] | 5/5 |
| Adult | 0.04 | three_way_all_l1 | 0.9939 | -0.000744 | [-0.001260, -0.000228] | 5/5 |
| Adult | 0.04 | age_range_multi_bin_mae_records | 0.2107 | -46.848358 | [-70.864401, -22.832316] | 5/5 |
| Diabetes | 0.0025 | age_range_mae_records | 0.5117 | -51.846364 | [-97.642817, -6.049911] | 5/5 |
| Diabetes | 0.0025 | age_histogram_mae_records | 0.7338 | -19.922908 | [-49.155739, +9.309924] | 4/5 |
| Diabetes | 0.0025 | three_way_age_l1 | 1.0029 | +0.000257 | [-0.001019, +0.001534] | 2/5 |
| Diabetes | 0.0025 | three_way_all_l1 | 1.0151 | +0.000995 | [+0.000229, +0.001762] | 1/5 |
| Diabetes | 0.0025 | age_range_multi_bin_mae_records | 0.4868 | -57.166940 | [-108.399902, -5.933978] | 5/5 |
| Diabetes | 0.01 | age_range_mae_records | 0.4321 | -39.307822 | [-56.164040, -22.451603] | 5/5 |
| Diabetes | 0.01 | age_histogram_mae_records | 0.7263 | -11.687311 | [-16.540142, -6.834479] | 5/5 |
| Diabetes | 0.01 | three_way_age_l1 | 1.0263 | +0.002318 | [-0.003476, +0.008113] | 1/5 |
| Diabetes | 0.01 | three_way_all_l1 | 0.9973 | -0.000170 | [-0.000815, +0.000474] | 3/5 |
| Diabetes | 0.01 | age_range_multi_bin_mae_records | 0.4037 | -43.911240 | [-63.405518, -24.416963] | 5/5 |
| Diabetes | 0.04 | age_range_mae_records | 0.4059 | -19.284791 | [-24.117328, -14.452255] | 5/5 |
| Diabetes | 0.04 | age_histogram_mae_records | 0.6682 | -6.577537 | [-8.503127, -4.651947] | 5/5 |
| Diabetes | 0.04 | three_way_age_l1 | 1.0002 | +0.000015 | [-0.000111, +0.000141] | 1/5 |
| Diabetes | 0.04 | three_way_all_l1 | 1.0004 | +0.000025 | [-0.000135, +0.000185] | 1/5 |
| Diabetes | 0.04 | age_range_multi_bin_mae_records | 0.3809 | -21.402667 | [-26.756882, -16.048452] | 5/5 |

## Range-width breakdown

Mean absolute errors in records; widths are encoded bins, not years. These use the original width strata.

| Dataset | rho | Width | DP MAE | Threshold MAE |
|---|---:|---|---:|---:|
| Adult | 0.0025 | 1-2 | 76.4736 | 45.1477 |
| Adult | 0.0025 | 11-20 | 163.3085 | 41.5331 |
| Adult | 0.0025 | 3-5 | 119.8740 | 48.6797 |
| Adult | 0.0025 | 6-10 | 157.0526 | 50.0054 |
| Adult | 0.01 | 1-2 | 40.8968 | 25.6809 |
| Adult | 0.01 | 11-20 | 77.1656 | 19.3522 |
| Adult | 0.01 | 3-5 | 72.1915 | 26.4239 |
| Adult | 0.01 | 6-10 | 88.4260 | 26.2590 |
| Adult | 0.04 | 1-2 | 26.6983 | 12.2884 |
| Adult | 0.04 | 11-20 | 64.7751 | 11.0783 |
| Adult | 0.04 | 3-5 | 50.8104 | 13.1262 |
| Adult | 0.04 | 6-10 | 72.0957 | 12.6591 |
| Diabetes | 0.0025 | 1-2 | 84.4324 | 57.5172 |
| Diabetes | 0.0025 | 11-20 | 60.8885 | 39.8587 |
| Diabetes | 0.0025 | 3-5 | 117.3992 | 51.0510 |
| Diabetes | 0.0025 | 6-10 | 122.1463 | 57.8625 |
| Diabetes | 0.01 | 1-2 | 48.4311 | 30.8276 |
| Diabetes | 0.01 | 11-20 | 46.3863 | 24.2721 |
| Diabetes | 0.01 | 3-5 | 73.3905 | 31.0600 |
| Diabetes | 0.01 | 6-10 | 86.9355 | 29.1247 |
| Diabetes | 0.04 | 1-2 | 22.4265 | 13.1684 |
| Diabetes | 0.04 | 11-20 | 23.3772 | 11.7770 |
| Diabetes | 0.04 | 3-5 | 33.6022 | 13.0014 |
| Diabetes | 0.04 | 6-10 | 41.5016 | 13.6404 |

## Scope and provenance

These results are for an age-only policy, unlike older threshold sweeps that relaxed multiple attributes. The threshold policy protects only single-coordinate substitutions on the declared graph, whereas the standard-DP comparator protects arbitrary bounded row substitutions. Do not describe the guarantees as identical. This is the repository's fixed-round AIM-style pipeline, not a new full upstream AIM benchmark. The settings/seeds were selected to match previous experiments; this is exploratory evidence, not independent confirmation of a tuned method or universal utility guarantees.

For the fine-age and age-three-way panels, the y-axis extends to at least the corresponding partition figure limit; it expands only if necessary to show all new observations. This keeps the shared metrics visually comparable without clipping results.

Every raw result records the original mechanism source hashes and baseline-result provenance. Each plotted DP row is checked against the original saved DP fit. The new theta1 policy uses the original connected transform without changing graph algebra. All original mechanism files, partition results and figures are preserved.

## Artifacts and reproduction

- [Six-panel figure](analysis/theta1-age-errors.png), [PDF](analysis/theta1-age-errors.pdf), [SVG](analysis/theta1-age-errors.svg).
- [Run metrics](analysis/run_metrics.csv), [summary](analysis/summary.csv), [paired contrasts](analysis/paired_contrasts.csv).
- [Individual range queries](analysis/range_query_errors.csv), [width summary](analysis/range_width_summary.csv), [age-bin errors](analysis/age_bin_errors.csv).
- Raw results: results/adult.json and results/diabetes.json; executed sources are archived beside them. Baseline paths and SHA-256 hashes identify the reused controls.
- [Protocol](PROTOCOL.md), [runner](run.py), [evaluation](evaluation.py), [analysis](analyze.py), [checks](validation.json).

Run from the repository root: .venv/Scripts/python.exe -m experiment.studies.archive.age_threshold_graph_only.run --check; then run that module with --dataset adult and --dataset diabetes, using separate BLOWFISH_JAX_CACHE paths; finally run .venv/Scripts/python.exe -m experiment.studies.archive.age_threshold_graph_only.analyze. Existing result documents resume only with unchanged metadata.

Procedural guidance: experimental-design, statistical-analysis and scientific-visualization skills. Kassis et al. (2026), Scientific Agent Skills, arXiv:2609.00065. This credits procedural guidance, not mechanism authorship or validation of these findings.
