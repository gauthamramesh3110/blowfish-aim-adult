# Diabetes result

> **Historical result — stale for the current mechanism.** This sweep used
> observed-rank numeric encoding. The current code uses public fixed-width
> bins. A new sweep is required.

The 100-run Diabetes sweep uses all 253,680 rows and 22 attributes. It keeps
the Adult protocol unchanged: five zCDP budgets, four arms, five paired seeds,
ten AIM rounds, and the same fitting settings. Lower error is better. See the
[policy](POLICY.md) and
[shared method](../README.md).

## Finding

> Under bounded privacy, the policy improves most range-query comparisons
> while leaving general three-way accuracy nearly unchanged.

### General three-way accuracy

The metric covers all 1,540 three-way marginals.

| `rho` | bounded standard | bounded policy | ratio | unbounded standard | unbounded policy | ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 0.000625 | 0.119174 | 0.115961 | 0.973 | 0.115075 | 0.117825 | 1.024 |
| 0.0025 | 0.112583 | 0.110440 | 0.981 | 0.111547 | 0.111542 | 1.000 |
| 0.01 | 0.111613 | 0.110355 | 0.989 | 0.110119 | 0.112743 | 1.024 |
| 0.04 | 0.109698 | 0.109781 | 1.001 | 0.109187 | 0.109711 | 1.005 |
| 0.16 | 0.107891 | 0.109208 | 1.012 | 0.107753 | 0.108774 | 1.009 |

![Three-way workload error](figures/workload-error.svg)

The average policy/standard ratio is `0.99` under bounded privacy and `1.01`
under unbounded privacy. Unlike Adult, Diabetes shows almost no broad
general-accuracy cost.

### Range-query accuracy

| Attribute | Bounded wins | Mean ratio | Unbounded wins | Mean ratio |
|---|---:|---:|---:|---:|
| BMI | 24/25 | 0.450 | 15/25 | 1.034 |
| general health | 10/10 | 0.550 | 0/10 | 1.223 |
| mental-health days | 21/25 | 0.805 | 13/25 | 1.024 |
| physical-health days | 20/25 | 0.783 | 3/25 | 1.266 |
| age | 20/20 | 0.561 | 12/20 | 0.966 |
| education | 12/15 | 0.696 | 13/15 | 0.878 |

Overall, policy-aware AIM wins 107 of 120 bounded comparisons (89%) and 56 of
120 unbounded comparisons (47%).

![Range-query ratios](figures/range-ratio-grid.svg)

The strongest example is the widest BMI interval at `rho=0.16`:

| Neighbour rule | Standard | Policy | Ratio |
|---|---:|---:|---:|
| bounded | 105.9 records | 14.9 records | 0.14 |
| unbounded | 75.1 records | 24.9 records | 0.33 |

![BMI range-query error](figures/range-bmi.svg)

Wide ranges improve more consistently than short ranges. That distinction is
why BMI’s unbounded mean ratio is slightly above one despite its strong widest-
range result.

## Interpretation and limits

The bounded range benefit seen on Adult also appears on Diabetes, but the cost
to general accuracy is dataset-dependent.

The CSV has no survey weights, so these are unweighted empirical counts. The
outcome is highly imbalanced, observed domains are learned from the data, and
the threshold radii are experimental privacy semantics rather than clinical
recommendations. The study evaluates the fitted model and no downstream task.

The complete measurements and transcript are in
`experiment/studies/policy_comparison/diabetes/results/`. The sweep completed in 10,422
seconds (2 h 53 m 42 s).
