# Age partition graph only: original pipeline results

This is the corrected experiment requested by the user. It supplies only a public partition policy graph to the existing graph3 pipeline. It does not use the previous constrained age_partition fitter or supply exact group totals. Every transformed coordinate, including component anchor coordinates, receives Gaussian noise. The ordinary Private-PGM fitter receives only these noisy observations and the bounded-public dataset size.

All 60 new fits completed: Adult and Diabetes; rho .0025, .01, .04; paired seeds 10-14; standard DP and partition graph. Original experiment.mechanism.optimized_aim.run is used with optimized=False and three_way=True, unchanged selection, Gaussian measurements and pgm.fit. Settings match the earlier graph3/standard3 comparison: 30/10/60 budget split, ten rounds, 1000 iterations per fit, 5000 final, 32 MiB cap, all two-ways plus three-ways <=256 cells. No covariance optimization. Exact executed sources and source hashes accompany the raw results.

The only numerical extension to the original graph solver is one anchor per connected component instead of one global anchor. This is necessary to invert P_G P_G.T for a disconnected policy and preserves all marginal directions. It does not supply actual totals: the component anchor queries are noised like all other query coordinates. The mathematical check confirmed connected-case parity, full reconstruction, exact edge sensitivity, noisy anchors, and ordinary unconstrained fitting. In a toy example true group totals [21,99] fitted as [21.68936114,98.31063886], showing that totals are not enforced.

Approved age groups: infant 0-1, child 2-12, teenage 13-17, young adult 18-39, middle age 40-64, senior 65+. Complete age edges within group; none across. Other attributes retain full coordinate graphs. Adult splits its original 15-19 bin at 18 in both arms; all other encoding is unchanged. Diabetes retains its 13 CDC age codes. Absent groups are displayed but excluded from mean group errors. The partition coordinate policy is not relabeled as arbitrary-record standard DP.

## Mean fitted-model errors

Lower is better. Count metrics are mean absolute error in records. Three-way metrics are mean normalized L1. Values are means across five algorithm seeds, not measurement-only calculations or sampled CSV errors.

| Dataset | rho | Arm | Partition-count MAE | Fine-age MAE | Age-three-way L1 | All-three-way L1 |
|---|---:|---|---:|---:|---:|---:|
| Adult | 0.0025 | Partition graph | 18.5710 | 70.6466 | 0.250069 | 0.188953 |
| Adult | 0.0025 | Standard DP | 114.7631 | 60.2530 | 0.239041 | 0.189964 |
| Adult | 0.01 | Partition graph | 9.3213 | 31.3120 | 0.215941 | 0.158710 |
| Adult | 0.01 | Standard DP | 61.3561 | 33.8671 | 0.207785 | 0.157159 |
| Adult | 0.04 | Partition graph | 1.6795 | 15.1730 | 0.152853 | 0.119265 |
| Adult | 0.04 | Standard DP | 51.6555 | 21.2723 | 0.153422 | 0.121109 |
| Diabetes | 0.0025 | Partition graph | 9.9611 | 78.2847 | 0.090348 | 0.064380 |
| Diabetes | 0.0025 | Standard DP | 164.7168 | 74.8488 | 0.089823 | 0.065923 |
| Diabetes | 0.01 | Partition graph | 3.5712 | 43.3211 | 0.090111 | 0.062224 |
| Diabetes | 0.01 | Standard DP | 90.2257 | 42.7014 | 0.088072 | 0.062022 |
| Diabetes | 0.04 | Partition graph | 1.7720 | 19.6339 | 0.079851 | 0.062664 |
| Diabetes | 0.04 | Standard DP | 44.8236 | 19.8213 | 0.079591 | 0.061896 |

## Paired contrasts

Changes are partition minus DP; negative favors partition. Intervals are descriptive 95% Student t intervals over five paired algorithm seeds, without multiplicity adjustment. They characterize algorithm randomness on these fixed datasets, not population uncertainty.

| Dataset | rho | Metric | Ratio of means | Mean difference | 95% interval | Seeds favoring partition |
|---|---:|---|---:|---:|---|---:|
| Adult | 0.0025 | partition_mae_records | 0.1618 | -96.192094 | [-156.538470, -35.845718] | 5/5 |
| Adult | 0.0025 | age_histogram_mae_records | 1.1725 | +10.393546 | [-9.350698, +30.137790] | 1/5 |
| Adult | 0.0025 | three_way_age_l1 | 1.0461 | +0.011027 | [+0.002003, +0.020051] | 0/5 |
| Adult | 0.0025 | three_way_all_l1 | 0.9947 | -0.001010 | [-0.009040, +0.007019] | 4/5 |
| Adult | 0.01 | partition_mae_records | 0.1519 | -52.034811 | [-83.265713, -20.803909] | 5/5 |
| Adult | 0.01 | age_histogram_mae_records | 0.9246 | -2.555098 | [-10.603347, +5.493150] | 3/5 |
| Adult | 0.01 | three_way_age_l1 | 1.0393 | +0.008156 | [-0.006473, +0.022784] | 1/5 |
| Adult | 0.01 | three_way_all_l1 | 1.0099 | +0.001551 | [-0.004177, +0.007279] | 3/5 |
| Adult | 0.04 | partition_mae_records | 0.0325 | -49.975923 | [-76.535244, -23.416602] | 5/5 |
| Adult | 0.04 | age_histogram_mae_records | 0.7133 | -6.099318 | [-11.631126, -0.567509] | 5/5 |
| Adult | 0.04 | three_way_age_l1 | 0.9963 | -0.000570 | [-0.003216, +0.002077] | 3/5 |
| Adult | 0.04 | three_way_all_l1 | 0.9848 | -0.001843 | [-0.002907, -0.000779] | 5/5 |
| Diabetes | 0.0025 | partition_mae_records | 0.0605 | -154.755666 | [-304.527712, -4.983619] | 5/5 |
| Diabetes | 0.0025 | age_histogram_mae_records | 1.0459 | +3.435966 | [-3.971835, +10.843767] | 1/5 |
| Diabetes | 0.0025 | three_way_age_l1 | 1.0058 | +0.000525 | [-0.003176, +0.004226] | 3/5 |
| Diabetes | 0.0025 | three_way_all_l1 | 0.9766 | -0.001543 | [-0.003294, +0.000208] | 5/5 |
| Diabetes | 0.01 | partition_mae_records | 0.0396 | -86.654508 | [-143.516600, -29.792415] | 5/5 |
| Diabetes | 0.01 | age_histogram_mae_records | 1.0145 | +0.619700 | [-10.736246, +11.975646] | 3/5 |
| Diabetes | 0.01 | three_way_age_l1 | 1.0232 | +0.002040 | [-0.002962, +0.007041] | 2/5 |
| Diabetes | 0.01 | three_way_all_l1 | 1.0033 | +0.000202 | [-0.000378, +0.000782] | 2/5 |
| Diabetes | 0.04 | partition_mae_records | 0.0395 | -43.051615 | [-56.228839, -29.874390] | 5/5 |
| Diabetes | 0.04 | age_histogram_mae_records | 0.9905 | -0.187463 | [-3.875434, +3.500507] | 2/5 |
| Diabetes | 0.04 | three_way_age_l1 | 1.0033 | +0.000261 | [+0.000153, +0.000368] | 0/5 |
| Diabetes | 0.04 | three_way_all_l1 | 1.0124 | +0.000768 | [+0.000662, +0.000873] | 0/5 |

## Each occupied partition

Mean absolute count error in records. Infant/child groups are absent on Adult; infant/child/teenage groups are absent on Diabetes.

| Dataset | rho | Group | True count | DP MAE | Partition MAE |
|---|---:|---|---:|---:|---:|
| Adult | 0.0025 | middle age | 12901 | 113.6794 | 13.2008 |
| Adult | 0.0025 | senior | 1336 | 154.8785 | 22.0047 |
| Adult | 0.0025 | teenage | 395 | 71.6342 | 21.0956 |
| Adult | 0.0025 | young adult | 17929 | 118.8605 | 17.9830 |
| Adult | 0.01 | middle age | 12901 | 62.7117 | 12.8484 |
| Adult | 0.01 | senior | 1336 | 48.4133 | 9.7315 |
| Adult | 0.01 | teenage | 395 | 27.8586 | 6.0592 |
| Adult | 0.01 | young adult | 17929 | 106.4409 | 8.6462 |
| Adult | 0.04 | middle age | 12901 | 50.9540 | 1.9673 |
| Adult | 0.04 | senior | 1336 | 68.7020 | 1.5613 |
| Adult | 0.04 | teenage | 395 | 26.2983 | 1.4642 |
| Adult | 0.04 | young adult | 17929 | 60.6676 | 1.7254 |
| Diabetes | 0.0025 | middle age | 126366 | 247.0752 | 9.8508 |
| Diabetes | 0.0025 | senior | 89070 | 138.7609 | 6.5868 |
| Diabetes | 0.0025 | young adult | 38244 | 108.3143 | 13.4458 |
| Diabetes | 0.01 | middle age | 126366 | 134.5155 | 2.8725 |
| Diabetes | 0.01 | senior | 89070 | 48.6197 | 3.0265 |
| Diabetes | 0.01 | young adult | 38244 | 87.5419 | 4.8147 |
| Diabetes | 0.04 | middle age | 126366 | 57.0515 | 1.4731 |
| Diabetes | 0.04 | senior | 89070 | 38.6080 | 2.3062 |
| Diabetes | 0.04 | young adult | 38244 | 38.8113 | 1.5367 |

## Why the graph alone can improve partition totals

For a single marginal reconstructed from its noisy transformed measurements, x_hat = P_G (Q_G x + z) = x + P_G z. Summing over a whole connected age group cancels every internal edge column of P_G and retains only that group's anchor noise. Thus the group count is noisy, but its error does not accumulate noise from every fine age bin independently. Individual age-bin counts still contain internal-edge noise. This explains why coarse partition totals can improve much more than fine bins under this representation, without any exact-total constraint. The fitted model combines multiple noisy measurements and positivity/public-N information, so its realized errors also depend on selection and fitting.

## Interpretation boundaries

These are measurements of the actual fitted models, with evaluation after the mechanism returns. Group-count errors are not forced to zero. Similar average three-way errors are not a formal equivalence or universal preservation guarantee. No new mechanism tuning was based on these runs. This exploratory correction uses settings/seeds chosen to match earlier threshold experiments. Because Adult's boundary-aligned encoding differs from the old threshold figure, old numerical results should not be treated as a matched threshold arm here. Standard DP was freshly rerun on the same encoding as partition Blowfish.

## Artifacts and reproduction

- [Figure](analysis/graph-only-partition-errors.png), [PDF](analysis/graph-only-partition-errors.pdf), [SVG](analysis/graph-only-partition-errors.svg).
- [Run metrics](analysis/run_metrics.csv), [summary](analysis/summary.csv), [paired contrasts](analysis/paired_contrasts.csv), [all partition counts](analysis/partition_counts.csv), [partition summary](analysis/partition_summary.csv), [age-bin errors](analysis/age_bin_errors.csv).
- Raw runs: results/adult.json and results/diabetes.json. Original mechanism sources and protocol are archived alongside each raw document; fingerprints are verified by analysis.
- [Protocol](PROTOCOL.md), [runner](run.py), [analysis code](analyze.py).

From the repository root, use .venv/Scripts/python.exe -m experiment.studies.archive.age_partition_graph_only.run --check; run the same module with --dataset adult and --dataset diabetes, each with its own BLOWFISH_JAX_CACHE; then run .venv/Scripts/python.exe -m experiment.studies.archive.age_partition_graph_only.analyze. All original mechanism files and previous study results remain intact.

Procedural guidance: experimental-design, statistical-analysis, scientific-visualization. Kassis et al. (2026), Scientific Agent Skills, arXiv:2609.00065. This acknowledges workflow guidance, not mechanism authorship or validation.
