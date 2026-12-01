# Rectangle frontier: two-dimensional ranges over ordered attributes

**Status:** pre-registered on 2026-11-24, before any fit. Changes made after
fitting starts are listed under [Deviations](#deviations).

## Question

Adult's six ordered attributes each get a threshold graph. When standard-DP
AIM and Blowfish AIM both optimise rectangle queries over pairs of those
attributes, does Blowfish give lower rectangle error, and at what cost in
three-way cell error?

## Rationale

Under the bounded Blowfish transform, reconstructed cell noise has covariance
proportional to the grounded product-graph Laplacian. A query's noise variance
is therefore its Dirichlet energy times the squared sensitivity.

- A rectangle over two attributes that both have threshold graphs changes only
  along its edges, so its energy is roughly its **perimeter**.
- Standard DP charges roughly the rectangle's **area**.

The [workload-frontier study](../workload_frontier/RESULT.md) crossed age
intervals with categorical cells that have complete graphs. That removed the
discount, and its range workload could not separate the arms. Here every axis
of every range table has a threshold graph.

## Predicted noise ratios, computed before fitting

These are ratios of expected reconstructed-noise L1 for a single measurement
of each table at equal ρ, Blowfish over standard DP. They are computed from the
public graphs only. Below 1 favours Blowfish.

| Range table | Rectangles | Cells of the same table |
|---|---:|---:|
| age × fnlwgt | 0.56 | 1.22 |
| age × education.num | 0.62 | 1.21 |
| age × capital.gain | 0.62 | 1.21 |
| age × capital.loss | 0.67 | 1.19 |
| age × hours.per.week | 0.60 | 1.21 |
| fnlwgt × education.num | 0.56 | 1.22 |
| fnlwgt × capital.gain | 0.54 | 1.23 |
| fnlwgt × capital.loss | 0.61 | 1.20 |
| fnlwgt × hours.per.week | 0.54 | 1.23 |
| education.num × capital.gain | 0.62 | 1.21 |
| education.num × capital.loss | 0.67 | 1.19 |
| education.num × hours.per.week | 0.60 | 1.21 |
| capital.gain × capital.loss | 0.68 | 1.18 |
| capital.gain × hours.per.week | 0.59 | 1.22 |
| capital.loss × hours.per.week | 0.64 | 1.20 |
| **Mean** | **0.61** | |

For 1-D ranges the ratios are 0.42–0.61. These ratios describe measurement
noise before fitting. Private-PGM, adaptive selection, and repeated
measurements all change the final error.

## Data, encoding, and policy

The Adult data, encoding, and policy are taken unchanged from the
[policy-comparison study](../policy_comparison/adult/POLICY.md), where each
threshold is justified. No θ is chosen for this study.

- 32,561 rows and 14 attributes, with fixed-width bins.
- Threshold graphs: age θ=2, hours.per.week θ=2, education.num θ=2,
  fnlwgt θ=2, capital.gain θ=1, capital.loss θ=2. Every categorical attribute
  has a complete graph.
- Bounded neighbours with a public row count.
- **Standard DP** protects replacement of one whole record.
- **Blowfish** protects a change to one attribute along a policy edge. Values
  far apart on an ordered attribute are not directly protected. The
  guarantees differ, and equal ρ gives comparable accounting only under each
  stated relation.

## Workload

| Part | Tables | Query per table | Table error |
|---|---|---|---|
| Cell, `C` | All 364 three-way marginals | Every cell | `Σ|err| / N` |
| Range, `R` | The 15 two-way marginals over pairs of ordered attributes | Every rectangle (interval × interval) | Mean over rectangles of `|err| / N` |

The objective is `E_α = α · E_R + (1 − α) · E_C`, with α ∈ {0, 0.5, 1}. The
workload-frontier study used five α levels, but α did not trace a trade-off
there, so three levels suffice to detect a trend.

## Mechanism

The mechanism is the adaptive AIM of the workload-frontier study, unchanged
apart from the range workload. That covers the schedule, annealing, terminal
round, pooling, the 32 MiB guard, iterations, the candidate set, and the
measurement in each arm.

```
score(r) = (1 − α) · wC(r) · [resC(r) − penC(r)] + α · wR(r) · [resR(r) − penR(r)]
```

- `wR(r) = (364/15) · Σ_{s∈R} |r ∩ s|`.
- The range view of a candidate applies intervals on each of its ordered
  attributes and keeps its other cells. A candidate with no ordered attribute
  is viewed as cells.
- `penR` is the expected reconstructed-noise L1 in the range view. It uses
  identity covariance for standard DP and the grounded product Laplacian for
  Blowfish. It is computed in separable form and checked against the dense
  operator.
- **Sensitivity.** Under one bounded replacement, every interval combination
  changes in at most two of the remaining coordinates by 1. So each range
  residual changes by at most 2, and the exponential mechanism uses
  `2 · max_r [(1 − α) wC(r) + α wR(r)]`.

## Grid

```
2 arms × 3 α × 3 ρ (0.01, 0.0025, 0.04) × 5 seeds (10–14) = 90 fits
```

Seeds are matched across arms and α. The fits at ρ=0.01 run first.

## Outcomes

- **Primary:** `E_R` and `E_C` on the fitted model.
- **Secondary:**
  - rectangle MAE in records, overall and by area (1, 2–4, 5–16, 17–64,
    65–256, >256 cells);
  - `E_R` for each table;
  - 1-D range MAE for each ordered attribute;
  - cell L1 on the 15 range tables;
  - the share of budget on candidates containing an ordered attribute;
  - adaptive rounds.

## Hypotheses

All contrasts are paired, Blowfish minus standard DP, over the five seeds,
with unadjusted two-sided 95% t intervals.

- **H1 (primary).** At α=1 and ρ=0.01, Blowfish has lower `E_R`.
  - *Supported* if the interval lies below zero.
  - *Falsified* if it lies above zero.
  - *Inconclusive* otherwise.
- **H2.** Blowfish's advantage in rectangle MAE grows with rectangle area. The
  Blowfish-to-standard-DP ratio of means falls across area strata at α=1 and
  ρ=0.01. This is descriptive.
- **H3.** At α=0, Blowfish's `E_C` is within 5% of standard DP's. The
  policy-comparison study found a ratio of 0.99. This is reported as a ratio
  of means with an interval, not as an equivalence test.
- **H4 (steering check, then frontier).** First check whether raising α from 0
  to 1 lowers each arm's `E_R`. Only if it does for both arms, count the
  standard-DP points dominated by a Blowfish point on both `E_R` and `E_C`.
  If steering fails, report the frontier as uninformative.
- **Replication.** Repeat H1 at ρ=0.0025 and ρ=0.04.

**Interpretation rules, fixed in advance.**

- If H1 holds and H3 holds, the policy improves rectangle accuracy at little
  cost to general accuracy, against a baseline that optimises rectangles too.
- If H1 holds but Blowfish's `E_C` is more than 5% worse, the result is a
  trade-off and is reported as one.
- If H1 fails, the predicted noise discount does not survive fitting and
  adaptive selection.

## Checks before the sweep

1. The separable penalty matches the dense reference on two- and three-way
   tables, for both arms.
2. The range view matches brute-force interval sums on several axes.
3. Monte Carlo expected range-view noise for one rectangle table, both arms.
4. The residual sensitivity stays at most 2 under random replacements, for
   one and two ordered axes.
5. A pilot fit at α=1, ρ=0.01, seed 10 for each arm, to check runtime and
   that the outputs are complete.

## Limitations

- One dataset, five seeds, and fixed public bins.
- All rectangles get equal weight, so wide rectangles dominate the count.
- capital.gain and capital.loss are heavily concentrated in their first bin.
- The two arms have different neighbour relations.

## Deviations

None. All 90 fits ran as specified. The H4 dominance count was skipped because the steering check failed, as the protocol requires. The cross-α dominance noted in RESULT.md is exploratory.
