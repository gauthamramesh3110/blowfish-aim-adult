# Age-threshold result

This 80-run study fixes `rho=0.16`, uses five paired seeds and both neighbor
relations, and varies only Adult's age threshold radius. Age has 16 public
five-year bins; `theta` is measured in bins. Each table entry is policy error
divided by the shared standard-DP error, so lower than one is better.

![Absolute age-range error by theta](figures/range-error-by-theta.svg)

![Policy/standard error ratio](figures/range-ratio-grid.svg)

## Bounded privacy

| `theta` | width 1–2 | width 3–5 | width 6–10 | width 11–20 |
|---:|---:|---:|---:|---:|
| 1 | 0.67 | 0.44 | 0.34 | 0.31 |
| 2 | 0.79 | 0.62 | 0.47 | 0.41 |
| 3 | 0.82 | 0.69 | 0.58 | 0.46 |
| 5 | 1.02 | 1.05 | 0.82 | 0.62 |
| 8 | 1.08 | 1.18 | 1.04 | 0.61 |
| 12 | 0.97 | 1.04 | 0.91 | 0.71 |
| 15 | 0.95 | 0.87 | 0.82 | 0.73 |

## Unbounded privacy

| `theta` | width 1–2 | width 3–5 | width 6–10 | width 11–20 |
|---:|---:|---:|---:|---:|
| 1 | 0.95 | 0.78 | 0.63 | 0.58 |
| 2 | 1.00 | 0.89 | 0.82 | 0.77 |
| 3 | 0.98 | 0.86 | 0.75 | 0.77 |
| 5 | 1.26 | 1.41 | 1.20 | 0.97 |
| 8 | 1.39 | 1.34 | 1.12 | 0.92 |
| 12 | 1.28 | 1.27 | 0.99 | 0.81 |
| 15 | 1.37 | 1.62 | 1.44 | 0.87 |

At the policy-comparison setting `theta=2`, the widest available age-range
error is 13.6 versus 33.3 records bounded (`0.41x`), and 23.0 versus 29.8
unbounded (`0.77x`). Smaller radii usually give stronger gains because they
protect fewer substitutions. Wide ranges retain an advantage even as the graph
approaches complete at `theta=15`; short unbounded ranges do not.

At `theta=15`, the age graph is complete, but other attribute policies remain
unchanged and the measurement strategies differ: the policy arm noises a
minimum-norm edge representation, whereas the standard arm noises cells
directly. Their empirical errors therefore need not match.

AIM selected an age-containing marginal in every policy run. The study varies
the transform radius, but selection remains part of the mechanism and can vary
by seed and theta.

Source: [`results/sweep.json`](results/sweep.json), regenerated with the current
fixed-width encoding.
