# Workload frontier: result

**Status:** stopped early. ρ=0.01 (primary) is complete; ρ=0.0025 and ρ=0.04
are partial. See the [protocol](PROTOCOL.md) and its deviation note.

## Primary outcome, ρ=0.01

Means over five seeds. DP is standard DP and BF is Blowfish with age θ=1.
Errors are mean normalized L1.

| α | `E_R`, DP / BF | `E_C`, DP / BF | 1-D age-range MAE in records, DP / BF |
|---:|---|---|---|
| 0 | 4.59% / 4.67% | 15.13% / 15.47% | 109 / 31 |
| 0.25 | 4.57% / 4.63% | 15.17% / 15.29% | 124 / 26 |
| 0.5 | 4.65% / 4.94% | 15.15% / 16.20% | 153 / 32 |
| 0.75 | 4.71% / 4.71% | 15.91% / 15.76% | 138 / 33 |
| 1 | 4.86% / 4.88% | 16.07% / 16.39% | 160 / 35 |

- **H1 is inconclusive.** The mean per-seed slope of the objective gap over α
  is −0.0031, with 95% interval [−0.0121, +0.0058].
- **H2 holds.** At α=0, Blowfish's `E_C` is 0.34 points higher, with interval
  [−0.74, +1.43]. It shows no improvement.
- **H3 should not be read as a Blowfish advantage.** Blowfish points dominate
  standard DP at α=0.75 and α=1. But standard DP's own α=0 point also beats
  those two points. Raising α made both errors worse in both arms, so there
  was no trade-off frontier to compare.
- **Secondary outcome.** Blowfish's 1-D age-range error is 3–5× lower at every
  α, and lower in all five seeds at every α. Optimising the range workload did
  not close this gap for standard DP; its 1-D error rose with α.

## Why the range workload failed

`E_R` crosses each age interval with every cell of two other attributes. Those
attributes have complete graphs, so the queries are smooth in age and sharp
everywhere else. The ratio of expected range-view noise, Blowfish over
standard DP, computed before fitting from public graphs:

| Table | Ratio |
|---|---:|
| age | 0.41 |
| age × sex, age × income | 0.71 |
| age × race | 0.95 |
| age × race × sex | 0.97 |
| age × education.num, age × occupation | 1.12 |

Most of the 78 three-way age tables have no discount, so `E_R` could not
separate the arms. This should have been tabulated before pre-registration.
The follow-up computes these ratios first and uses rectangle queries over
ordered attributes that all have threshold graphs.

## Partial replication

At ρ=0.0025 (34 fits, one seed complete across all α) and ρ=0.04 (4 fits),
the data are too sparse to analyse. They are kept in `results/cases/`.

## Artifacts

`analysis/` holds `summary.csv`, `paired.csv`, `slopes.csv`, `dominance.csv`,
`frontier.png`, and `objective_gap.png`. They are generated from all 88 saved
cases.
