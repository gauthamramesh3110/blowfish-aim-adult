# Adult result

The 100-run Adult sweep compares four arms across five zCDP budgets and five
paired seeds. It uses the current public fixed-width encoding and threshold-only
policy. Lower error is better. See the [policy](POLICY.md) and
[shared method](../README.md).

## Finding

> Under bounded privacy, the threshold policy leaves general three-way accuracy
> essentially unchanged while improving 112 of 115 range-query comparisons.
> Under unbounded privacy, the range benefit is less consistent and general
> error is 7% higher.

### General three-way accuracy

The metric is mean normalized L1 error over all 364 three-way marginals.

| `rho` | bounded standard | bounded policy | ratio | unbounded standard | unbounded policy | ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 0.000625 | 0.2808 | 0.2733 | 0.97 | 0.2433 | 0.2817 | 1.16 |
| 0.0025 | 0.2144 | 0.2074 | 0.97 | 0.1976 | 0.2110 | 1.07 |
| 0.01 | 0.1776 | 0.1756 | 0.99 | 0.1687 | 0.1781 | 1.06 |
| 0.04 | 0.1527 | 0.1579 | 1.03 | 0.1444 | 0.1563 | 1.08 |
| 0.16 | 0.1408 | 0.1380 | 0.98 | 0.1377 | 0.1391 | 1.01 |

![Three-way workload error](figures/workload-error.svg)

Averaged across budgets, the policy/standard ratio is `0.99` under bounded
privacy and `1.07` under unbounded privacy.

### Range-query accuracy

At `rho=0.16`, age-range errors in records are:

| Arm | width 1–2 | width 3–5 | width 6–10 | width 11–20 |
|---|---:|---:|---:|---:|
| bounded standard | 16.9 | 25.7 | 34.0 | 33.3 |
| bounded policy | 13.4 | 16.1 | 16.1 | **13.6** |
| unbounded standard | 14.0 | 20.0 | 27.4 | 29.8 |
| unbounded policy | 14.0 | 17.8 | 22.3 | **23.0** |

![Age range-query error](figures/range-age.svg)

For the widest available bounded age intervals, policy error is
`13.6 / 33.3 = 0.41`, a 59% reduction. Across every ordered attribute, budget,
and available width:

| Neighbor rule | Cells where policy is better |
|---|---:|
| Bounded | **112 / 115 (97%)** |
| Unbounded | **65 / 115 (57%)** |

![Range-query policy/standard ratio](figures/range-ratio-by-attribute.svg)

The largest bounded improvement at `rho=0.16` is for final-weight intervals
wider than 20 bins: error falls from 57.8 to 15.9 records (`0.28x`). The
unbounded results are mixed by attribute: capital loss and final weight improve
most consistently, while education number and hours per week average slightly
above parity.

## Interpretation and limits

Bounded threshold graphs let interior edge contributions cancel in a wide
interval. Unbounded bottom edges reduce that cancellation. The policy moves
utility toward the ordered ranges it names; it is not a universal improvement.

This result covers one dataset, one policy, five seeds, and a fitted model
rather than sampled synthetic records. No downstream task was tested. Full
graphs retain every pairwise substitution within each categorical attribute;
only the six declared ordered attributes use threshold graphs. The Cartesian
product policy still defines the whole-record neighboring relation.

Source: [`results/sweep.json`](results/sweep.json), regenerated with the current
mechanism and analyzed from the saved JSON.
