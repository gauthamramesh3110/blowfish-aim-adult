# Diabetes result

The 100-run Diabetes sweep uses all 253,680 rows and 22 attributes. It compares
four arms across five zCDP budgets and five paired seeds with the current public
fixed-width encoding and threshold-only policy. Lower error is better. See the
[policy](POLICY.md) and [shared method](../README.md).

## Finding

> The policy leaves general three-way accuracy unchanged. Under bounded
> privacy it improves 83 of 95 range-query comparisons; under unbounded privacy
> it improves 45 of 95, with strongly attribute-dependent behavior.

### General three-way accuracy

The metric covers all 1,540 three-way marginals.

| `rho` | bounded standard | bounded policy | ratio | unbounded standard | unbounded policy | ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 0.000625 | 0.1059 | 0.1054 | 1.00 | 0.1057 | 0.1059 | 1.00 |
| 0.0025 | 0.1049 | 0.1044 | 1.00 | 0.1053 | 0.1048 | 0.99 |
| 0.01 | 0.1050 | 0.1048 | 1.00 | 0.1042 | 0.1050 | 1.01 |
| 0.04 | 0.1041 | 0.1040 | 1.00 | 0.1040 | 0.1040 | 1.00 |
| 0.16 | 0.1040 | 0.1039 | 1.00 | 0.1039 | 0.1039 | 1.00 |

![Three-way workload error](figures/workload-error.svg)

The average policy/standard ratio is `1.00` under both neighbour relations.

### Range-query accuracy

| Attribute | Bounded wins | Mean ratio | Unbounded wins | Mean ratio |
|---|---:|---:|---:|---:|
| BMI | 20/20 | 0.381 | 10/20 | 1.084 |
| general health | 10/10 | 0.657 | 5/10 | 0.992 |
| mental-health days | 5/15 | 1.054 | 10/15 | 0.933 |
| physical-health days | 15/15 | 0.723 | 0/15 | 1.096 |
| age | 20/20 | 0.577 | 8/20 | 1.136 |
| education | 13/15 | 0.619 | 12/15 | 0.869 |

Overall, policy-aware AIM wins 83 of 95 bounded comparisons (87%) and 45 of
95 unbounded comparisons (47%).

![Range-query ratios](figures/range-ratio-grid.svg)

For BMI intervals 11–20 bins wide at `rho=0.16`:

| Neighbour rule | Standard | Policy | Ratio |
|---|---:|---:|---:|
| bounded | 35.9 records | 10.6 records | 0.29 |
| unbounded | 28.2 records | 25.5 records | 0.90 |

![BMI range-query error](figures/range-bmi.svg)

The aggregate hides real variation. Bounded mental-health intervals 6–10 bins
wide are worse (`1.23x`) at every budget, whereas the same unbounded queries
improve to `0.56x`. The policy should therefore be judged against the actual
declared workload, not only an overall win rate.

## Interpretation and limits

The bounded range benefit seen on Adult replicates on Diabetes while the
general workload cost remains dataset-dependent. The CSV has no survey weights,
so these are unweighted empirical counts. The outcome is highly imbalanced,
the threshold radii are experimental privacy semantics rather than clinical
recommendations, and no downstream task was tested.

Source: [`results/sweep.json`](results/sweep.json), regenerated with the current
mechanism and analyzed from the saved JSON.
