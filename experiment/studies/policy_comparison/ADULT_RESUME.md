# Adult policy-comparison résumé

> **Experimental branch note:** The saved 100-run sweep predates the dense
> solver. A four-arm check at `rho=0.16`, seed 0 selected the same marginals and
> changed workload errors by at most `5.3e-7`, but the full sweep has not been
> regenerated on this branch.

## Experiment setup

The Adult dataset has 32,561 rows and 14 attributes. The experiment ran:

```text
5 privacy budgets × 4 configurations × 5 seeds = 100 runs
```

| | Standard-DP AIM | Blowfish-aware AIM |
|---|---|---|
| **Bounded neighbours** | `bounded-standard` | `bounded-policy` |
| **Unbounded neighbours** | `unbounded-standard` | `unbounded-policy` |

All four configurations used the same budgets and seeds. Every reported value
is an error, so **lower is better**.

## Result 1: general accuracy becomes slightly worse

General accuracy is the mean error over all 364 three-way marginals.

| `rho` | bounded standard DP | bounded policy | policy / standard DP | unbounded standard DP | unbounded policy | policy / standard DP |
|---|---:|---:|---:|---:|---:|---:|
| 0.000625 | 0.3978 | 0.4411 | 1.11 | 0.3464 | 0.4480 | 1.29 |
| 0.0025 | 0.3010 | 0.3282 | 1.09 | 0.2739 | 0.3312 | 1.21 |
| 0.01 | 0.2435 | 0.2492 | 1.02 | 0.2222 | 0.2548 | 1.15 |
| 0.04 | 0.2024 | 0.2076 | 1.03 | 0.1959 | 0.2081 | 1.06 |
| 0.16 | 0.1894 | 0.1894 | 1.00 | 0.1858 | 0.1918 | 1.03 |

![Three-way workload error](../../../docs/figures/policy_comparison/adult/workload-error.svg)

Across the five budgets, policy-aware AIM had approximately:

- **5% more general error under bounded DP**;
- **15% more general error under unbounded DP**.

The difference gets smaller as the privacy budget grows. At `rho = 0.16`, the
two bounded configurations are effectively tied on this metric.

## Result 2: wide range queries can become much better

A range query asks for the count in an interval, such as “age 30 to 60.” Range
errors are measured in records and grouped by interval width.

At the largest budget (`rho = 0.16`), the age results were:

| configuration | width 1–2 | width 3–5 | width 6–10 | width 11–20 | width >20 |
|---|---:|---:|---:|---:|---:|
| bounded standard DP | 19.4 | 34.0 | 53.9 | 86.7 | 113.4 |
| bounded policy | 18.0 | 26.7 | 30.7 | 32.1 | **32.0** |
| unbounded standard DP | 13.7 | 24.5 | 37.8 | 58.0 | 81.0 |
| unbounded policy | 19.7 | 30.1 | 35.9 | 42.3 | 48.8 |

![Age range-query error](../../../docs/figures/policy_comparison/adult/range-age.svg)

The bounded-policy error stays fairly flat as intervals become wider. The
bounded-standard error grows because a wide interval combines the errors from
many cells.

For the widest age band, bounded policy has `32.0 / 113.4 = 0.28` times the
standard-DP error—about a **72% reduction**.

Across every ordered attribute, budget, and available width band:

| Neighbour rule | Comparisons where policy is better |
|---|---:|
| Bounded | **76 / 120 (63%)** |
| Unbounded | **32 / 120 (27%)** |

![Range-query policy/standard-DP ratio](../../../docs/figures/policy_comparison/adult/range-ratio-by-attribute.svg)

The benefit is therefore strongest for wide intervals under bounded DP. It is
not universal: narrow intervals and many unbounded comparisons are worse.

## Why bounded and unbounded differ

Under bounded DP, changing one row from one value to another is a single
neighbouring-dataset change. Standard-DP AIM must protect every such replacement.
The Blowfish graph can restrict which replacements need direct protection, so
there is more room to improve the targeted queries.

Under unbounded DP, the basic change is adding or removing a row. Standard-DP AIM
already handles substitutions indirectly as two changes. Adding policy edges
does not create the same relaxation, so the policy version has less room to
help and can cost more.

## Answer to the research question

The results support this statement:

> A Blowfish-aware AIM measurement can improve wide range-query accuracy,
> especially with bounded neighbours, while slightly reducing general
> cell-level accuracy.

They do **not** show that Blowfish-aware AIM is better overall.

## Limits of the experiment

- One dataset and one manually chosen policy were tested.
- Each setting has only five random seeds.
- AIM uses 10 rounds for 91 possible two-way marginals, so most candidates are
  never measured.
- Results are computed on the fitted model, not a sampled synthetic CSV.
- No classifier or other downstream task was tested.
- Some policy choices, especially partition graphs, intentionally reveal coarse
  groups under bounded DP and must be justified separately.

The raw measurements are in
`experiment/results/policy_comparison/adult/sweep.json`. Run
`experiment/studies/policy_comparison/analyze.py --full` to print the complete
budget-by-attribute tables. Detailed sensitivity values and regression checks remain in
[`policy-aware-aim-spec.md`](../../../docs/policy-aware-aim-spec.md) as technical reference.
