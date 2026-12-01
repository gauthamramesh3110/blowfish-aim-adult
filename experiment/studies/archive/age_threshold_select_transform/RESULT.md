# Age theta=1: transformation in SELECT and MEASURE

Completed 30 new fits (15 per dataset); reused 60 matched fits from the previous experiment, with source/data/settings/result hashes verified. The new arm transforms the true-versus-fitted residual with the same Q used for measurement, subtracts expected transformed Gaussian L1 noise, and calibrates the exponential mechanism to the common maximum transformed L1 edge sensitivity. Original measurement, fitting, candidate set, encodings and privacy allocation are unchanged. The preceding two arms and figures remain intact.

Age-only protection between adjacent encoded bins (theta1) on both datasets, other coordinate graphs complete. Adult 17 age bins15-17,18-19,20-24,...,90-94; Diabetes 13 bands18-24,...,80+. Full data. Budgets .0025/.01/.04, seeds10-14, ten rounds, 1000 fitting iterations/5000 final, 32 MiB cap, eligible three-way candidates <=256 cells, warm/selection/measurement shares 30/10/60. No new exact constraints or workload weights. This is the repository's fixed-round AIM-style pipeline.

The primary range metric averages all 153 Adult or 91 Diabetes contiguous bin intervals, including width-one and the public full-domain total. Fine-age MAE averages individual age-bin count errors. Age-three-way L1 is the mean normalized L1 across every age-containing three-way table. Evaluate fitted models; no synthetic sampling. Dots are all five seed outcomes; lines are means. Axes preserve the previous figure limits unless additional observations require expansion.

## Mean errors

Lower is better; range/fine errors in records. Means over five algorithm seeds.

| Dataset | rho | Arm | Range MAE | Fine-age MAE | Age-three-way L1 | All-three-way L1 |
|---|---:|---|---:|---:|---:|---:|
| Adult | 0.0025 | Blowfish: SELECT + MEASURE | 51.7091 | 52.1554 | 0.304613 | 0.223339 |
| Adult | 0.0025 | Standard DP | 130.6118 | 60.2530 | 0.239041 | 0.189964 |
| Adult | 0.0025 | Blowfish: MEASURE only | 47.0433 | 45.8029 | 0.244900 | 0.193466 |
| Adult | 0.01 | Blowfish: SELECT + MEASURE | 24.6148 | 24.5096 | 0.215986 | 0.177669 |
| Adult | 0.01 | Standard DP | 71.6574 | 33.8671 | 0.207785 | 0.157159 |
| Adult | 0.01 | Blowfish: MEASURE only | 24.9156 | 26.8898 | 0.214849 | 0.161439 |
| Adult | 0.04 | Blowfish: SELECT + MEASURE | 14.3308 | 15.9433 | 0.186254 | 0.147624 |
| Adult | 0.04 | Standard DP | 55.1214 | 21.2723 | 0.153422 | 0.121109 |
| Adult | 0.04 | Blowfish: MEASURE only | 12.4181 | 11.7296 | 0.152226 | 0.120365 |
| Diabetes | 0.0025 | Blowfish: SELECT + MEASURE | 64.7541 | 60.5320 | 0.095562 | 0.070426 |
| Diabetes | 0.0025 | Standard DP | 106.1814 | 74.8488 | 0.089823 | 0.065923 |
| Diabetes | 0.0025 | Blowfish: MEASURE only | 54.3350 | 54.9259 | 0.090080 | 0.066918 |
| Diabetes | 0.01 | Blowfish: SELECT + MEASURE | 28.3238 | 30.9909 | 0.085619 | 0.072874 |
| Diabetes | 0.01 | Standard DP | 69.2184 | 42.7014 | 0.088072 | 0.062022 |
| Diabetes | 0.01 | Blowfish: MEASURE only | 29.9106 | 31.0141 | 0.090390 | 0.061852 |
| Diabetes | 0.04 | Blowfish: SELECT + MEASURE | 13.0369 | 15.1621 | 0.084565 | 0.072451 |
| Diabetes | 0.04 | Standard DP | 32.4620 | 19.8213 | 0.079591 | 0.061896 |
| Diabetes | 0.04 | Blowfish: MEASURE only | 13.1772 | 13.2438 | 0.079606 | 0.061921 |

## Observed outcome

The new arm has lower mean range and fine-age errors than Standard DP in all six dataset/budget settings. Adding the SELECT transformation to the previous Blowfish arm gives mixed incremental results: range error improves in three settings, fine-age error improves in two (one only negligibly), and age-containing three-way error improves only for Diabetes at rho0.01. All-three-way error is higher than MEASURE only in all six settings. These counts describe observed means, not statistically established effects or general utility guarantees.

Percent change relative to MEASURE only; negative favors SELECT+MEASURE.

| Dataset | rho | Range MAE change | Fine-age MAE change | Age-three-way change |
|---|---:|---:|---:|---:|
| Adult | 0.0025 | +9.92% | +13.87% | +24.38% |
| Adult | 0.01 | -1.21% | -8.85% | +0.53% |
| Adult | 0.04 | +15.40% | +35.92% | +22.35% |
| Diabetes | 0.0025 | +19.18% | +10.21% | +6.09% |
| Diabetes | 0.01 | -5.31% | -0.07% | -5.28% |
| Diabetes | 0.04 | -1.06% | +14.48% | +6.23% |

## Paired comparisons

SELECT+MEASURE minus comparator; negative favors the new arm. Descriptive95% Student t intervals use the five matched algorithm seeds, without multiplicity adjustment. They describe algorithm randomness on these fixed datasets. Similarity or intervals including zero do not establish equivalence. These are exploratory comparisons, with no tuning based on these results.

| Dataset | rho | Comparator | Metric | Ratio of means | Mean difference | 95% interval | New better seeds |
|---|---:|---|---|---:|---:|---|---:|
| Adult | 0.0025 | Standard DP | age_range_mae_records | 0.3959 | -78.902749 | [-146.591106, -11.214392] | 5/5 |
| Adult | 0.0025 | Standard DP | age_histogram_mae_records | 0.8656 | -8.097586 | [-35.609869, +19.414698] | 3/5 |
| Adult | 0.0025 | Standard DP | three_way_age_l1 | 1.2743 | +0.065572 | [+0.057225, +0.073919] | 0/5 |
| Adult | 0.0025 | Standard DP | three_way_all_l1 | 1.1757 | +0.033375 | [+0.027487, +0.039264] | 0/5 |
| Adult | 0.0025 | Standard DP | age_range_multi_bin_mae_records | 0.3705 | -87.753394 | [-160.791627, -14.715162] | 5/5 |
| Adult | 0.0025 | Blowfish: MEASURE only | age_range_mae_records | 1.0992 | +4.665805 | [-29.447465, +38.779075] | 3/5 |
| Adult | 0.0025 | Blowfish: MEASURE only | age_histogram_mae_records | 1.1387 | +6.352498 | [-30.665187, +43.370183] | 3/5 |
| Adult | 0.0025 | Blowfish: MEASURE only | three_way_age_l1 | 1.2438 | +0.059713 | [+0.045380, +0.074046] | 0/5 |
| Adult | 0.0025 | Blowfish: MEASURE only | three_way_all_l1 | 1.1544 | +0.029873 | [+0.026428, +0.033318] | 0/5 |
| Adult | 0.0025 | Blowfish: MEASURE only | age_range_multi_bin_mae_records | 1.0944 | +4.454968 | [-29.570111, +38.480048] | 3/5 |
| Adult | 0.01 | Standard DP | age_range_mae_records | 0.3435 | -47.042587 | [-70.301296, -23.783878] | 5/5 |
| Adult | 0.01 | Standard DP | age_histogram_mae_records | 0.7237 | -9.357463 | [-19.051018, +0.336092] | 4/5 |
| Adult | 0.01 | Standard DP | three_way_age_l1 | 1.0395 | +0.008201 | [-0.006324, +0.022725] | 1/5 |
| Adult | 0.01 | Standard DP | three_way_all_l1 | 1.1305 | +0.020510 | [+0.014629, +0.026392] | 0/5 |
| Adult | 0.01 | Standard DP | age_range_multi_bin_mae_records | 0.3224 | -51.753228 | [-77.169302, -26.337154] | 5/5 |
| Adult | 0.01 | Blowfish: MEASURE only | age_range_mae_records | 0.9879 | -0.300830 | [-10.234478, +9.632818] | 3/5 |
| Adult | 0.01 | Blowfish: MEASURE only | age_histogram_mae_records | 0.9115 | -2.380169 | [-17.161712, +12.401374] | 2/5 |
| Adult | 0.01 | Blowfish: MEASURE only | three_way_age_l1 | 1.0053 | +0.001136 | [-0.006690, +0.008962] | 1/5 |
| Adult | 0.01 | Blowfish: MEASURE only | three_way_all_l1 | 1.1005 | +0.016231 | [+0.014134, +0.018328] | 0/5 |
| Adult | 0.01 | Blowfish: MEASURE only | age_range_multi_bin_mae_records | 0.9983 | -0.040913 | [-9.638567, +9.556741] | 3/5 |
| Adult | 0.04 | Standard DP | age_range_mae_records | 0.2600 | -40.790561 | [-60.671670, -20.909452] | 5/5 |
| Adult | 0.04 | Standard DP | age_histogram_mae_records | 0.7495 | -5.329000 | [-11.748567, +1.090568] | 5/5 |
| Adult | 0.04 | Standard DP | three_way_age_l1 | 1.2140 | +0.032832 | [+0.028298, +0.037366] | 0/5 |
| Adult | 0.04 | Standard DP | three_way_all_l1 | 1.2189 | +0.026515 | [+0.023170, +0.029860] | 0/5 |
| Adult | 0.04 | Standard DP | age_range_multi_bin_mae_records | 0.2381 | -45.223256 | [-67.017499, -23.429014] | 5/5 |
| Adult | 0.04 | Blowfish: MEASURE only | age_range_mae_records | 1.1540 | +1.912722 | [-1.594367, +5.419811] | 1/5 |
| Adult | 0.04 | Blowfish: MEASURE only | age_histogram_mae_records | 1.3592 | +4.213683 | [-1.478201, +9.905568] | 1/5 |
| Adult | 0.04 | Blowfish: MEASURE only | three_way_age_l1 | 1.2235 | +0.034028 | [+0.029930, +0.038126] | 0/5 |
| Adult | 0.04 | Blowfish: MEASURE only | three_way_all_l1 | 1.2265 | +0.027259 | [+0.023784, +0.030733] | 0/5 |
| Adult | 0.04 | Blowfish: MEASURE only | age_range_multi_bin_mae_records | 1.1300 | +1.625102 | [-1.686572, +4.936775] | 1/5 |
| Diabetes | 0.0025 | Standard DP | age_range_mae_records | 0.6098 | -41.427303 | [-94.503278, +11.648671] | 5/5 |
| Diabetes | 0.0025 | Standard DP | age_histogram_mae_records | 0.8087 | -14.316714 | [-33.286902, +4.653475] | 3/5 |
| Diabetes | 0.0025 | Standard DP | three_way_age_l1 | 1.0639 | +0.005739 | [-0.005531, +0.017008] | 1/5 |
| Diabetes | 0.0025 | Standard DP | three_way_all_l1 | 1.0683 | +0.004503 | [+0.002553, +0.006453] | 0/5 |
| Diabetes | 0.0025 | Standard DP | age_range_multi_bin_mae_records | 0.5876 | -45.945735 | [-105.864662, +13.973193] | 5/5 |
| Diabetes | 0.0025 | Blowfish: MEASURE only | age_range_mae_records | 1.1918 | +10.419061 | [-15.268147, +36.106268] | 2/5 |
| Diabetes | 0.0025 | Blowfish: MEASURE only | age_histogram_mae_records | 1.1021 | +5.606194 | [-18.473168, +29.685556] | 2/5 |
| Diabetes | 0.0025 | Blowfish: MEASURE only | three_way_age_l1 | 1.0609 | +0.005482 | [-0.005169, +0.016133] | 1/5 |
| Diabetes | 0.0025 | Blowfish: MEASURE only | three_way_all_l1 | 1.0524 | +0.003508 | [+0.000974, +0.006041] | 0/5 |
| Diabetes | 0.0025 | Blowfish: MEASURE only | age_range_multi_bin_mae_records | 1.2069 | +11.221205 | [-14.755368, +37.197778] | 2/5 |
| Diabetes | 0.01 | Standard DP | age_range_mae_records | 0.4092 | -40.894620 | [-63.043009, -18.746232] | 5/5 |
| Diabetes | 0.01 | Standard DP | age_histogram_mae_records | 0.7258 | -11.710524 | [-26.987183, +3.566135] | 4/5 |
| Diabetes | 0.01 | Standard DP | three_way_age_l1 | 0.9721 | -0.002453 | [-0.007904, +0.002998] | 4/5 |
| Diabetes | 0.01 | Standard DP | three_way_all_l1 | 1.1750 | +0.010851 | [+0.010380, +0.011323] | 0/5 |
| Diabetes | 0.01 | Standard DP | age_range_multi_bin_mae_records | 0.3786 | -45.758636 | [-71.413257, -20.104016] | 5/5 |
| Diabetes | 0.01 | Blowfish: MEASURE only | age_range_mae_records | 0.9469 | -1.586799 | [-12.568583, +9.394986] | 3/5 |
| Diabetes | 0.01 | Blowfish: MEASURE only | age_histogram_mae_records | 0.9993 | -0.023213 | [-14.898022, +14.851596] | 3/5 |
| Diabetes | 0.01 | Blowfish: MEASURE only | three_way_age_l1 | 0.9472 | -0.004771 | [-0.005501, -0.004041] | 5/5 |
| Diabetes | 0.01 | Blowfish: MEASURE only | three_way_all_l1 | 1.1782 | +0.011022 | [+0.010681, +0.011363] | 0/5 |
| Diabetes | 0.01 | Blowfish: MEASURE only | age_range_multi_bin_mae_records | 0.9379 | -1.847396 | [-12.952711, +9.257918] | 3/5 |
| Diabetes | 0.04 | Standard DP | age_range_mae_records | 0.4016 | -19.425086 | [-27.456915, -11.393258] | 5/5 |
| Diabetes | 0.04 | Standard DP | age_histogram_mae_records | 0.7649 | -4.659238 | [-11.415486, +2.097010] | 4/5 |
| Diabetes | 0.04 | Standard DP | three_way_age_l1 | 1.0625 | +0.004974 | [+0.004857, +0.005091] | 0/5 |
| Diabetes | 0.04 | Standard DP | three_way_all_l1 | 1.1705 | +0.010555 | [+0.010474, +0.010637] | 0/5 |
| Diabetes | 0.04 | Standard DP | age_range_multi_bin_mae_records | 0.3669 | -21.886061 | [-30.190092, -13.582031] | 5/5 |
| Diabetes | 0.04 | Blowfish: MEASURE only | age_range_mae_records | 0.9894 | -0.140295 | [-5.449832, +5.169242] | 4/5 |
| Diabetes | 0.04 | Blowfish: MEASURE only | age_histogram_mae_records | 1.1448 | +1.918299 | [-3.216358, +7.052955] | 2/5 |
| Diabetes | 0.04 | Blowfish: MEASURE only | three_way_age_l1 | 1.0623 | +0.004959 | [+0.004864, +0.005054] | 0/5 |
| Diabetes | 0.04 | Blowfish: MEASURE only | three_way_all_l1 | 1.1701 | +0.010530 | [+0.010450, +0.010610] | 0/5 |
| Diabetes | 0.04 | Blowfish: MEASURE only | age_range_multi_bin_mae_records | 0.9633 | -0.483394 | [-5.867161, +4.900374] | 4/5 |

## Selection diagnostics

Age-containing selections across all 50 adaptive rounds in each dataset/budget/arm. These are descriptive mechanism traces, not additional independent replicates or evidence of a causal bottleneck. Public conditional score-sensitivity bounds are in selection_history.csv; private score values are not returned by the mechanism.

| Dataset | rho | Arm | Age rounds | Total rounds | Age fraction |
|---|---:|---|---:|---:|---:|
| adult | 0.0025 | Blowfish: SELECT + MEASURE | 8 | 50 | 0.160 |
| adult | 0.0025 | Standard DP | 11 | 50 | 0.220 |
| adult | 0.0025 | Blowfish: MEASURE only | 9 | 50 | 0.180 |
| adult | 0.01 | Blowfish: SELECT + MEASURE | 11 | 50 | 0.220 |
| adult | 0.01 | Standard DP | 10 | 50 | 0.200 |
| adult | 0.01 | Blowfish: MEASURE only | 10 | 50 | 0.200 |
| adult | 0.04 | Blowfish: SELECT + MEASURE | 10 | 50 | 0.200 |
| adult | 0.04 | Standard DP | 15 | 50 | 0.300 |
| adult | 0.04 | Blowfish: MEASURE only | 15 | 50 | 0.300 |
| diabetes | 0.0025 | Blowfish: SELECT + MEASURE | 9 | 50 | 0.180 |
| diabetes | 0.0025 | Standard DP | 10 | 50 | 0.200 |
| diabetes | 0.0025 | Blowfish: MEASURE only | 10 | 50 | 0.200 |
| diabetes | 0.01 | Blowfish: SELECT + MEASURE | 15 | 50 | 0.300 |
| diabetes | 0.01 | Standard DP | 11 | 50 | 0.220 |
| diabetes | 0.01 | Blowfish: MEASURE only | 10 | 50 | 0.200 |
| diabetes | 0.04 | Blowfish: SELECT + MEASURE | 15 | 50 | 0.300 |
| diabetes | 0.04 | Standard DP | 15 | 50 | 0.300 |
| diabetes | 0.04 | Blowfish: MEASURE only | 15 | 50 | 0.300 |


## Interpretation and scope

A transformed SELECT score is not guaranteed to improve utility: it changes the error geometry, its expected-noise subtraction and the sensitivity used in randomized selection. The graph transformation supplies a valid score representation, while utility depends on how that representation ranks feasible measurements. This ablation tests that direct choice; it does not establish optimal selection or novelty. Standard DP protects arbitrary bounded row substitutions; the age-only Blowfish arms protect edges in the specified coordinate graph. The guarantees differ. Read numerical comparisons before making utility claims.

## Artifacts

[Figure](analysis/theta1-select-measure-errors.png), [PDF](analysis/theta1-select-measure-errors.pdf), [SVG](analysis/theta1-select-measure-errors.svg). [Run metrics](analysis/run_metrics.csv), [paired contrasts](analysis/paired_contrasts.csv), [summary](analysis/summary.csv), [selection summary](analysis/selection_summary.csv), [protocol](PROTOCOL.md), [checks](validation.json). Raw results and executed source archives are under results/.

Reproduce from repository root: run the study module with --check, then --dataset adult and --dataset diabetes using distinct BLOWFISH_JAX_CACHE paths, then run the analyze module. Existing result documents resume only with identical metadata.
