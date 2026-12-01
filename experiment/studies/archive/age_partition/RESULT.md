# Age partition experiment: completed fitted-model results

The Windows Security exclusion enabled JAX. The graph calibration, disconnected-subspace reconstruction, exact group invariants and constrained-PGM toy checks passed after fixing the keyword-only model constructor. All 18 full-dataset fitted-model runs completed: two datasets, three arms, three paired seeds. This report supersedes the earlier runtime-blocked status; the NumPy measurement calculations remain separate diagnostics.

Approved groups: infant 0–1, child 2–12, teenage 13–17, young adult 18–39, middle age 40–64, senior 65+. Other attributes retain full single-coordinate substitution protection. Cross-group age substitution is not protected. Bounded privacy only, public N. Age group totals are invariant and permitted to be exact in the partition arm.

Adult has ages 17–90; its original 15–19 histogram bin is split at 18 in ALL arms. Diabetes retains its 13 age codes: young-adult codes 1–4, middle-age 5–9, senior 10–13. Empty infant/child groups, and Diabetes's empty teenage group, are displayed in raw outputs but excluded from mean partition-count error.

## Observed fitted-model errors

Lower is better. These are means across three algorithm seeds, not expected measurement-noise calculations.

| Dataset | Arm | Partition MAE (records) | Fine-age MAE (records) | Age-three-way normalized L1 | All-three-way normalized L1 |
|---|---|---:|---:|---:|---:|
| Adult | Standard DP | 44.43 | 19.9654 | 0.152314 | 0.120165 |
| Adult | Full graph control | 53.27 | 20.6603 | 0.153827 | 0.121741 |
| Adult | Age partition | 2.442e-11 | 13.7751 | 0.154395 | 0.121463 |
| Diabetes | Standard DP | 21.87 | 17.3938 | 0.079544 | 0.061895 |
| Diabetes | Full graph control | 46.63 | 21.6556 | 0.079646 | 0.061871 |
| Diabetes | Age partition | 5.821e-11 | 13.7552 | 0.079490 | 0.061812 |

## Paired comparisons with standard DP

- Adult: partition/DP age-three-way ratio of means 1.013660; mean paired change +1.368%, descriptive 95% interval [-2.559%, +5.294%]. Fine-age ratio of means 0.689946.
- Diabetes: partition/DP age-three-way ratio of means 0.999323; mean paired change -0.068%, descriptive 95% interval [-0.239%, +0.104%]. Fine-age ratio of means 0.790809.

Exact group totals are enforced INSIDE generation using the constrained marginal oracle at every fit. Evaluation does not overwrite fitted counts. Returned model potentials and marginals agree; group errors are numerical roundoff. This is an intentional disclosure permitted by the disconnected policy, not an improvement in privacy.

The three-way age comparison uses all three-way marginals containing age (Adult: 78, Diabetes: 210). The all-three-way metric is reported separately. Full graph is the same graph measurement family with all age substitutions connected, to distinguish policy effects from changes in measurement representation. Full graph's complete single-coordinate policy is not relabeled as arbitrary-record-substitution standard DP.

The figures show all seed observations and mean marks; descriptive 95% t intervals and paired differences are in CSV files. Three seeds at one budget do not establish formal equivalence, non-inferiority across budgets, or population generalization. A confidence interval containing zero is not proof that methods match. The +/-10% interpretive reference in the protocol was not used as an equivalence test.

This is the repository's fixed-round select–measure–fit pipeline, not a complete upstream AIM benchmark. All arms share two-way plus eligible three-way candidates (<=256 cells), 32 MiB model cap, 10 rounds, 1000 iterations per fit and 5000 final iterations, rho=.04 with 30/10/60 allocation. The selector uses the same raw-L1 sensitivity 2 and expected-noise penalty. There is no covariance search. Query selections may differ adaptively.

No sampled synthetic CSV is scored: errors are calculated from the fitted distributions. Sampling would add error unless group counts were preserved through stratified generation.

## Artifacts

- [Figure](analysis/age-partition-errors.png), [PDF](analysis/age-partition-errors.pdf), [SVG](analysis/age-partition-errors.svg).
- [Run metrics](analysis/run_metrics.csv), [summary and descriptive intervals](analysis/summary.csv), [paired contrasts](analysis/paired_contrasts.csv), [all partition counts](analysis/partition_counts.csv).
- Raw runs: results/adult.json and results/diabetes.json. Each records data/source fingerprints and runtime versions.
- [Protocol](PROTOCOL.md), [runner](run.py), [measurement-only diagnostic](measurement_check.py).

Run reproduction commands from the repository root with separate JAX caches; existing result documents are resumed only when settings and fingerprints match. Original experiments and figures are unchanged.

## Error for each occupied age partition

Mean absolute errors in records over the three seeds. Partition-arm values below 1e-8 are displayed as zero.

| Dataset | Group | True count | DP MAE | Full-graph MAE | Partition MAE |
|---|---|---:|---:|---:|---:|
| Adult | middle age | 12901 | 58.8752 | 67.0303 | 0 |
| Adult | senior | 1336 | 54.2773 | 90.3244 | 0 |
| Adult | teenage | 395 | 9.8184 | 16.2214 | 0 |
| Adult | young adult | 17929 | 54.7532 | 39.5156 | 0 |
| Diabetes | middle age | 126366 | 29.7437 | 39.0804 | 0 |
| Diabetes | senior | 89070 | 17.9738 | 40.8026 | 0 |
| Diabetes | young adult | 38244 | 17.9045 | 60.0153 | 0 |

## Software and procedural guidance

The implementation uses the existing NumPy/SciPy/JAX/Private-PGM environment; exact versions and source fingerprints are recorded in the raw result documents. Experimental-design, statistical-analysis, and scientific-visualization procedural guidance came from Scientific Agent Skills.

Kassis, T., Agarwal, V., He, Y., Patel, D., and Brueckner, A. M. (2026). Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. [arXiv:2609.00065](https://arxiv.org/abs/2609.00065). This credits workflow guidance, not the Blowfish method or validation of these results.
