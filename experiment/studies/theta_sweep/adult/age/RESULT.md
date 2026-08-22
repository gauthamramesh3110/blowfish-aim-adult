# Age-threshold result

> **Historical result — stale for the current mechanism.** This sweep used 73
> observed age ranks. The current declaration uses 16 public five-year bins,
> so its theta values and utility readings are not comparable.

This bounded study fixes `rho=0.16`, uses five seeds, and varies only Adult’s
age threshold radius. Each value is policy error divided by the shared
standard-DP error, so lower than one is better.

![Absolute age-range error by theta](figures/range-error-by-theta.svg)

![Policy/standard error ratio](figures/range-ratio-grid.svg)

| `theta` | width 1–2 | width 3–5 | width 6–10 | width 11–20 | width >20 | >20 wins |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.50 | 0.30 | 0.19 | 0.12 | 0.09 | 5/5 |
| 2 | 0.69 | 0.46 | 0.29 | 0.18 | 0.13 | 5/5 |
| 4 | 0.77 | 0.62 | 0.44 | 0.27 | 0.19 | 5/5 |
| 7 | 0.93 | 0.79 | 0.57 | 0.37 | 0.28 | 5/5 |
| 10 | 0.90 | 0.77 | 0.65 | 0.48 | 0.36 | 5/5 |
| 20 | 1.19 | 1.15 | 0.97 | 0.73 | 0.83 | 4/5 |
| 40 | 1.06 | 1.06 | 0.99 | 0.90 | 1.13 | 2/5 |
| 72 | 0.96 | 0.98 | 0.93 | 0.80 | 1.07 | 3/5 |

Smaller radii give the best utility because they protect fewer substitutions.
At the project’s current `theta=7`, the widest-range error is 32.0 records,
versus 113.4 for standard-DP AIM. At `theta=40` and the complete age graph
(`theta=72`), that wide-range advantage mostly disappears.

AIM selected exactly one age-containing marginal in every run, so the curve is
not caused by measuring age more often. It reflects the policy transform and
reconstruction geometry.

Source: `experiment/studies/theta_sweep/adult/age/results/sweep.json`.
