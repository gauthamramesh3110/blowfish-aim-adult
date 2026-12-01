# Rectangle frontier: result

All 90 fits completed on 2026-11-24 under the [protocol](PROTOCOL.md), with
no deviations. Contrasts are paired over seeds 10–14 (Blowfish minus standard
DP) with unadjusted two-sided 95% t intervals. Tables are in
[`analysis/`](analysis/).

## Summary

- **H1 (primary) is supported.** At α=1 and ρ=0.01, Blowfish's rectangle error
  is 0.55× standard DP's, and all five seeds favour it. The result replicates
  at ρ=0.0025 (0.47×) and ρ=0.04 (0.65×).
- **H2 holds descriptively.** The advantage grows with rectangle area, from
  0.87× for single cells to 0.35× above 64 cells at ρ=0.01.
- **H3 holds at ρ=0.01 and 0.04.** At ρ=0.0025, Blowfish's cell error is 5.5%
  *lower*, which falls outside the ±5% band in the favourable direction.
- **H4 failed its steering check.** Raising α from 0 to 1 did not lower
  rectangle error in either arm at any budget. By the pre-registered rule, the
  α frontier is uninformative.

The policy gives a large rectangle advantage at little or no cost in
three-way cell error. The range-aware selection score did not produce that
advantage. It is already present at α=0, where both arms run the ordinary
cell workload.

## H1: rectangle error `E_R` at α=1

| ρ | Standard DP | Blowfish | Ratio | Difference [95% CI] | Seeds favouring Blowfish | Verdict |
|---|---:|---:|---:|---|---:|---|
| **0.01** | **0.376%** | **0.207%** | **0.55** | **−0.169 [−0.214, −0.125] pp** | **5/5** | **supported** |
| 0.0025 | 0.630% | 0.298% | 0.47 | −0.332 [−0.407, −0.258] pp | 5/5 | supported |
| 0.04 | 0.225% | 0.146% | 0.65 | −0.080 [−0.126, −0.033] pp | 5/5 | supported |

`E_R` is the mean absolute rectangle error as a percentage of N. The
pre-fit prediction for single measurements averaged 0.61 across tables, and
the fitted ratios bracket it. The advantage narrows as ρ grows, because both
arms move toward a non-noise error floor.

Per table at ρ=0.01, the ratio ranges from 0.29 for fnlwgt × hours.per.week to
0.87 for education.num × capital.loss. Tables involving fnlwgt gain most, and
education.num × capital.loss is the only table where a seed favours standard
DP ([`per_table_alpha1.csv`](analysis/per_table_alpha1.csv)).

## H2: advantage by rectangle area, α=1

Rectangle MAE is in records. The ratio is Blowfish over standard DP, from
five-seed means.

| Area (cells) | ρ=0.0025 | ρ=0.01 | ρ=0.04 |
|---|---:|---:|---:|
| 1 | 0.78 | 0.87 | 0.95 |
| 2–4 | 0.71 | 0.81 | 0.89 |
| 5–16 | 0.61 | 0.70 | 0.79 |
| 17–64 | 0.47 | 0.54 | 0.64 |
| 65–256 | 0.31 | 0.34 | 0.43 |
| >256 | 0.31 | 0.35 | 0.35 |

The ratio falls with area at every budget, as the perimeter-versus-area
argument predicts. It flattens above 64 cells. At ρ=0.04, the intervals for
areas 1 and 2–4 include zero ([`area_ratio.png`](analysis/area_ratio.png)).

## H3: cell error `E_C` at α=0

| ρ | Standard DP | Blowfish | Ratio | Difference [95% CI] | Within 5% |
|---|---:|---:|---:|---|---|
| 0.0025 | 20.56% | 19.42% | 0.94 | −1.14 [−1.97, −0.31] pp | no, favourable |
| 0.01 | 14.97% | 14.92% | 1.00 | −0.05 [−0.72, +0.62] pp | yes |
| 0.04 | 10.82% | 11.00% | 1.02 | +0.18 [−0.21, +0.57] pp | yes |

The ρ=0.01 ratio matches the policy-comparison study's 0.99. This is a ratio
of means with an interval, not an equivalence test.

## H4: steering check

| ρ | `E_R`, α=0 → α=1, standard DP | `E_R`, α=0 → α=1, Blowfish |
|---|---|---|
| 0.0025 | 0.464% → 0.630% | 0.286% → 0.298% |
| 0.01 | 0.309% → 0.376% | 0.188% → 0.207% |
| 0.04 | 0.180% → 0.225% | 0.128% → 0.146% |

Optimising for rectangles made rectangle error worse in both arms and raised
cell error by 4–6 pp ([`frontier.png`](analysis/frontier.png)). At α=1, both
arms place 88–98% of the measurement budget on ordered-attribute candidates and
run about half as many rounds (8–19 versus 19–32 at α=0). A likely
explanation is that selection concentrates on the 15 two-way range tables.
Private-PGM then loses the three-way structure that also constrains those
tables. The study does not test this explanation.

The dominance count was not run, as the protocol requires.

**Exploratory, not pre-registered.** At ρ=0.0025 and ρ=0.01, Blowfish at α=0
or α=0.5 is lower on both `E_R` and `E_C` than every standard-DP point. At
ρ=0.04, Blowfish has lower `E_R` but about 0.2 pp higher `E_C` than standard DP
at α=0.

## Interpretation

Under the pre-registered rules, H1 and H3 hold. Against a baseline that also
optimises rectangles, the policy improves rectangle accuracy at little cost to
three-way accuracy.

There are two qualifications.

1. **The gain comes from measurement noise, not selection.** Blowfish's
   rectangle advantage at α=0 (0.61× at ρ=0.01) is nearly as large as at α=1.
   The mixed score with the range penalty adds nothing useful in this design.
2. **The savings-for-more-marginals idea is not supported at ρ≥0.01.** Cell
   error improves only at the smallest budget, where the 95% interval is below
   zero.

The arms protect different neighbour relations. Blowfish does not directly
protect far-apart values on an ordered attribute. Equal ρ gives comparable
accounting only under each stated relation.

## Limitations

- One dataset, five seeds, fixed public bins, and unadjusted intervals across
  three budgets and several hypotheses.
- Every rectangle gets equal weight, so wide rectangles dominate `E_R`, and
  wide rectangles are where the discount is largest.
- capital.gain and capital.loss are concentrated in their first bin.
- The steering failure means the study does not show how to trade one
  workload against the other.

## Follow-up: best-case gain from reallocation (exploratory)

[`allocation_ceiling.py`](allocation_ceiling.py) asks whether giving back
Blowfish's range advantage could buy cell accuracy. It needs no new fits. For
each Blowfish α=0 run it keeps the measured family and its measurement budget.
It then re-solves the allocation from public noise formulas to minimise AIM's
own weighted cell-noise objective. The range constraint is set either to
Blowfish's own range noise or to the same measurements priced under standard
DP. The model covers measurement noise only.

- **Rectangles.** In 13 of 15 runs, no measured clique contains two ordered
  attributes. Rectangle answers come from the model, so there is no rectangle
  budget to give back. In the two runs that measured one, the best case is
  worth a 1.1–1.2× cell budget, under 2% in `E_C`.
- **1-D ranges.** The range constraint never binds. The allocation that is
  best for cells already gives range noise 0.32–0.39× standard DP's, which is
  better than Blowfish's baseline of 0.42–0.49×. Giving back range accuracy
  buys nothing, because the range advantage costs nothing.
- **Allocation in general.** Re-solving AIM's own allocation without any
  range constraint is worth about a 1.8× cell budget in this noise model. This
  is a crude 11–13% `E_C` estimate, using `E_C ∝ ρ^−0.21` from these runs. It
  is not specific to Blowfish, and it ignores selection, annealing, and fitting.

Outputs: [`allocation_ceiling.csv`](analysis/allocation_ceiling.csv) and
[`allocation_ceiling_summary.csv`](analysis/allocation_ceiling_summary.csv).
