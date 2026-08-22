# Adult result

> **Historical result — stale for the current mechanism.** This sweep used
> observed-rank/quantile encoding and partition policies for three categorical
> attributes. The current code uses fixed-width numeric bins and full graphs
> for every categorical attribute. A new sweep is required.

The 100-run Adult sweep compares four arms across five zCDP budgets and five
paired seeds. Lower error is better. See the [policy](POLICY.md) and
[shared method](../README.md).

## Finding

> The policy improves many wide range queries—especially under bounded
> privacy—but slightly worsens general marginal accuracy.

### General three-way accuracy

The metric is mean normalized L1 error over all 364 three-way marginals.

| `rho` | bounded standard | bounded policy | ratio | unbounded standard | unbounded policy | ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 0.000625 | 0.3978 | 0.4411 | 1.11 | 0.3464 | 0.4480 | 1.29 |
| 0.0025 | 0.3010 | 0.3282 | 1.09 | 0.2739 | 0.3312 | 1.21 |
| 0.01 | 0.2435 | 0.2492 | 1.02 | 0.2222 | 0.2548 | 1.15 |
| 0.04 | 0.2024 | 0.2076 | 1.03 | 0.1959 | 0.2081 | 1.06 |
| 0.16 | 0.1894 | 0.1894 | 1.00 | 0.1858 | 0.1918 | 1.03 |

![Three-way workload error](figures/workload-error.svg)

Averaged across budgets, policy-aware AIM has about 5% more error under
bounded privacy and 15% more under unbounded privacy. The gap narrows as the
budget grows.

### Range-query accuracy

At `rho=0.16`, age-range errors in records are:

| Arm | width 1–2 | width 3–5 | width 6–10 | width 11–20 | width >20 |
|---|---:|---:|---:|---:|---:|
| bounded standard | 19.4 | 34.0 | 53.9 | 86.7 | 113.4 |
| bounded policy | 18.0 | 26.7 | 30.7 | 32.1 | **32.0** |
| unbounded standard | 13.7 | 24.5 | 37.8 | 58.0 | 81.0 |
| unbounded policy | 19.7 | 30.1 | 35.9 | 42.3 | 48.8 |

![Age range-query error](figures/range-age.svg)

For the widest bounded age intervals, policy error is `32.0 / 113.4 = 0.28`,
a 72% reduction. Across every ordered attribute, budget, and available width:

| Neighbour rule | Cells where policy is better |
|---|---:|
| Bounded | **76 / 120 (63%)** |
| Unbounded | **32 / 120 (27%)** |

![Range-query policy/standard ratio](figures/range-ratio-by-attribute.svg)

The benefit is concentrated in wide intervals. Narrow intervals and most
unbounded comparisons do not improve.

## Interpretation and limits

Bounded threshold graphs let error inside a wide interval cancel, while
unbounded bottom edges reduce that effect. The policy therefore moves utility
toward the queries it targets; it is not better overall.

This result covers one dataset, one policy, five seeds, and a fitted model
rather than sampled synthetic records. No downstream task was tested. Adult’s
bounded partition graphs also disclose their coarse blocks; see
[`POLICY.md`](POLICY.md).

The raw measurements are in
`experiment/studies/policy_comparison/adult/results/sweep.json`.

The saved sweep predates the dense solver. A current four-arm check selected
the same marginals and changed workload errors by at most `5.3e-7`, but the full
sweep has not been regenerated on the new backend.
