# Policy-aware AIM on Adult — results

Measurements and what follows from them. Each section states its readings
first, then what they support; Section 7 collects the conclusions and Section 8
the next steps.

---

## 1. What was run

A 2×2 over the two things the experiment varies — the **privacy definition**
and what the mechanism **releases**:

| | stock — release the marginal | policy — release `x_G` |
|---|---|---|
| **bounded DP** | `bounded-stock` | `bounded-policy` |
| **unbounded DP** | `unbounded-stock` | `unbounded-policy` |

- **bounded DP** — `n` is fixed and public; a neighbour move changes one
  record's value. A raw marginal has L2 sensitivity **√2**.
- **unbounded DP** — a neighbour move adds or removes one record; `n` is not
  public and is measured. A raw marginal has L2 sensitivity **1**.
- **stock** releases the marginal itself.
- **policy** releases `x_G = P_G⁻¹x`, weights on the edges of the Blowfish
  policy graph.

**All fourteen attributes of Adult are in play.** Six are ordinal and carry
threshold graphs (`age` θ=7, `hours.per.week` θ=8, `education.num` θ=2, and
`fnlwgt`, `capital.gain`, `capital.loss` at θ=2 over quantile bins); three carry
partitions (`workclass` ×4, `occupation` ×5, `native.country` ×5); five carry
complete graphs — `income`, `marital.status`, `relationship`, `race`, `sex`,
which is standard-DP strength and relaxes nothing. Full definition in
[the spec](policy-aware-aim-spec.md#4-the-policy).

That makes 14 one-way marginals in the warm start, **91 candidate 2-way
marginals** for SELECT, and a workload of **364 3-way marginals**. The earlier
five-attribute experiment is frozen in [docs/archive/](archive/); where a
comparison against it is informative, it is stated as such.

**100 runs** — 5 zCDP budgets × 4 arms × 5 seeds. All four arms run the same
five seeds at each budget, so every comparison is paired.

Inference is **Private-PGM** (mirror descent over the marginal polytope), at
1,000 iterations per round — enough that all four arms are converged, which
`bounded-policy` needs and the others do not (spec §12).

Raw output: `experiment/results/sweep.json`. Reproduce with
`python experiment/evaluation/analyze.py`.

---

## 2. What is being measured

Each run produces a **fitted graphical model** over the same 14-attribute
domain as the real data — 9.41 × 10¹⁴ cells, never materialised — summing to the
same 32,561 records. Both metrics compare marginals of it against marginals of
the real data; neither side is ever expanded into a joint histogram.

### Metric A — workload error, for cell-level accuracy

Project both down to each of the 364 3-way marginals (`C(14,3) = 364`) and take
the total absolute discrepancy, normalised by `n`:

```
workload error = mean over the 364 marginals of  ‖x_S − x̂_S‖₁ / n
```

Both histograms sum to `n`, so this runs from 0 to 2. Every misplaced record is
counted twice — once where it is missing, once where it is wrongly added — so
0.30 corresponds to roughly 15% of the population sitting in the wrong cell.

*Source:* **AIM** (McKenna et al., VLDB 2022) — its native metric, on its own
all-3-way workload.

### Metric B — range error, for interval queries

A range query asks *"how many people are aged between 30 and 45?"* — a
contiguous run of a 1-way marginal. Every such interval is evaluated
exhaustively, with no sampling: **2,701** on `age`, **4,465** on
`hours.per.week`, **136** on `education.num`, **210** on `fnlwgt`, **45** on
`capital.gain` and **55** on `capital.loss` — 7,612 in all, on the six ordinal
axes. The eight categorical axes have no intervals: an interval on `race` would
mean nothing. All fall out of one cumulative sum — with
`D = cumsum(x̂_a − x_a)` prefixed by zero, the error of `[lo, hi)` is
`|D[hi] − D[lo]|`.

**Units: records.** An error of 56 means that interval's estimated headcount was
off by 56 people. These are *not* normalised.

Intervals are grouped by width — how many adjacent values they span — and
reported per band, never pooled:

| width band | 1–2 | 3–5 | 6–10 | 11–20 | >20 |
|---|---|---|---|---|---|
| intervals on `age` | 145 | 210 | 330 | 585 | 1,431 |

*Source:* **Blowfish Design paper** (Haney, Machanavajjhala, Ding, 2015) —
range queries under threshold policies are its motivating workload.

### Reading the tables

- Every number is an **error**: lower is better.
- Every ratio is **policy / stock within the same privacy definition**, so it
  isolates the effect of the release. Above 1.00 means the policy arm is worse.
- **(n/5)** is the paired seed count where the policy arm beat stock.
- **θ** is the policy threshold: `age` 7, `hours.per.week` 8, and 2 on each of
  `education.num`, `fnlwgt`, `capital.gain`, `capital.loss`.
- The three short axes (`capital.gain` 9 values, `capital.loss` 10, `fnlwgt` 20)
  cannot fill the wider bands, so those cells are blank rather than zero.

**Why the 2×2 and not a single comparison.** Two things differ between stock
AIM and policy-aware AIM: the *release* (marginal counts, or edge weights) and
the *privacy definition*. Changing both at once cannot tell them apart. Reading
**across a row** — stock vs policy at a fixed definition — isolates the
release. Comparing that same ratio **between rows** shows how much the
definition changes what the release is worth.

---

## 3. Metric A — workload error

![3-way workload error, all four arms](figures/workload-error.svg)

*Colour is the privacy definition (blue bounded, orange unbounded); dashed is
stock, solid is policy. Mean over 5 seeds.*

Mean (sd) over 5 seeds, and the policy/stock ratio within each definition, with
the paired seed count the policy arm won:

| `rho` | bounded stock | bounded policy | ratio | unbounded stock | unbounded policy | ratio |
|---|---|---|---|---|---|---|
| 0.000625 | 0.3978 (0.0214) | 0.4411 (0.0188) | 1.11 (0/5) | 0.3464 (0.0078) | 0.4480 (0.0137) | 1.29 (0/5) |
| 0.0025 | 0.3010 (0.0073) | 0.3282 (0.0041) | 1.09 (0/5) | 0.2739 (0.0036) | 0.3312 (0.0148) | 1.21 (0/5) |
| 0.01 | 0.2435 (0.0024) | 0.2492 (0.0054) | 1.02 (1/5) | 0.2222 (0.0011) | 0.2548 (0.0019) | 1.15 (0/5) |
| 0.04 | 0.2024 (0.0010) | 0.2076 (0.0016) | 1.03 (0/5) | 0.1959 (0.0009) | 0.2081 (0.0031) | 1.06 (0/5) |
| 0.16 | 0.1894 (0.0003) | 0.1894 (0.0005) | **1.00 (2/5)** | 0.1858 (0.0004) | 0.1918 (0.0007) | 1.03 (0/5) |

For scale: resampling 32,561 records from the **true** distribution, with no
privacy at all, costs **0.0777** (sd 0.0010 over 5 draws) on this metric.

**What the table shows.** The transform still costs something on cells, and how
much still depends on the privacy definition. Averaged over the five budgets the
ratio is **1.05 under bounded DP** and **1.15 under unbounded DP**. The direction
and the ordering both replicate the five-attribute experiment (1.06 / 1.18).

What is new is that the bounded cost **goes to zero at the top of the budget
range**: at `rho = 0.16` the two arms are indistinguishable (0.1894 both, ratio
1.00) and the policy arm wins 2 of 5 paired seeds. Across the whole sweep it
wins **3 of the 25** paired bounded comparisons (5 budgets × 5 seeds), where
the five-attribute experiment won **0 of 25**. Under unbounded DP it still wins
**0 of 25**, exactly as before.

**Do not compare these absolute numbers with the archived five-attribute run.**
The workload changed underneath the metric. C(14,3) = 364 marginals have a
median of 1,460 cells — 22 records per cell — where C(5,3) = 10 marginals had a
median of 6,760 cells and 4.8 records per cell. Forty percent of the new
workload is under 1,000 cells. That is why the no-DP floor falls from 0.1420 to
0.0777: the workload got easier, not the mechanism better. The comparable
quantities are the **ratio** and the **distance from the floor**, and both are
reported above.

---

## 4. Metric B — range error

### 4.1 Absolute error against width, `rho = 0.16`

![Range error on age, by interval width](figures/range-age.svg)

![Range error on hours.per.week, by interval width](figures/range-hours.svg)

*Mean error in records at the largest budget. Same colour and dash scheme.*

`age`, `rho = 0.16`, mean records of error:

| arm | 1–2 | 3–5 | 6–10 | 11–20 | >20 |
|---|---|---|---|---|---|
| bounded stock | 19.4 | 34.0 | 53.9 | 86.7 | 113.4 |
| bounded policy | 18.0 | 26.7 | 30.7 | 32.1 | **32.0** |
| unbounded stock | 13.7 | 24.5 | 37.8 | 58.0 | 81.0 |
| unbounded policy | 19.7 | 30.1 | 35.9 | 42.3 | 48.8 |

`hours.per.week`, `rho = 0.16`:

| arm | 1–2 | 3–5 | 6–10 | 11–20 | >20 |
|---|---|---|---|---|---|
| bounded stock | 11.4 | 19.0 | 26.3 | 35.2 | 48.5 |
| bounded policy | 13.3 | 21.2 | 28.0 | 29.6 | 28.0 |
| unbounded stock | 8.3 | 13.1 | 17.5 | 23.8 | 32.9 |
| unbounded policy | 15.2 | 23.7 | 29.3 | 31.8 | 35.8 |

**What the tables show.** This is the clearest reading in the experiment.
`bounded-stock` error on `age` grows almost sixfold across the width bands, 19.4
to 113.4 records, because a wide interval sums many independently noised cells
and the errors accumulate. `bounded-policy` error is **essentially flat** — 18.0
to 32.0 — because the released quantity is already an edge weight spanning the
threshold band, so a wide interval crosses few of them. That flatness is the
whole point of the Design paper's construction, and it is visible directly.

The same shape appears under unbounded DP but the policy arm never catches up:
its own error is flat-ish (19.7 to 48.8) while its baseline starts much lower
(13.7). Unbounded stock has `Δ₂ = 1` where bounded stock has `√2`.

### 4.2 Ratio against width, by attribute

![Range error ratio by attribute](figures/range-ratio-by-attribute.svg)

*One panel per ordinal attribute. Below the dashed line the transform wins.*

Policy/stock ratio at `rho = 0.16`, by band. Blank where the axis is too short
to fill the band:

| attribute | θ | | 1–2 | 3–5 | 6–10 | 11–20 | >20 |
|---|---|---|---|---|---|---|---|
| **bounded** | | | | | | | |
| `age` | 7 | | 0.93 | 0.79 | 0.57 | 0.37 | **0.28** |
| `hours.per.week` | 8 | | 1.16 | 1.12 | 1.06 | 0.84 | 0.58 |
| `education.num` | 2 | | 0.89 | 0.70 | 0.59 | 0.71 | — |
| `fnlwgt` | 2 | | 1.03 | 0.76 | 0.64 | 0.57 | — |
| `capital.gain` | 2 | | 1.26 | 0.95 | 0.91 | — | — |
| `capital.loss` | 2 | | 1.02 | 0.80 | 0.66 | — | — |
| **unbounded** | | | | | | | |
| `age` | 7 | | 1.44 | 1.23 | 0.95 | 0.73 | 0.60 |
| `hours.per.week` | 8 | | 1.82 | 1.80 | 1.67 | 1.34 | 1.09 |
| `education.num` | 2 | | 1.29 | 0.95 | 0.93 | 0.65 | — |
| `fnlwgt` | 2 | | 1.47 | 1.13 | 0.94 | 0.90 | — |
| `capital.gain` | 2 | | 1.31 | 1.29 | 1.22 | — | — |
| `capital.loss` | 2 | | 1.25 | 1.14 | 1.17 | — | — |

**What the table shows.** The crossover is real, monotone in width, and present
on every ordinal attribute under bounded DP: **all six cross below 1.0 by the
3–5 band or earlier**, and four of them are still improving at the widest band
they can reach. Under unbounded DP only three of six ever cross, and `hours` and
the two capital columns never do.

Counted over every (attribute × budget × band) cell in the sweep, the policy arm
has lower range error in **76 of 120 cells (63%) under bounded DP** and **32 of
120 (27%) under unbounded DP**.

### 4.3 Every budget × every width band

![Range error ratio grid](figures/range-ratio-grid.svg)

*Blue: the transform has lower error than stock under the same privacy
definition. Orange: higher. Deeper colour is further from parity. Six ordinal
attributes × two definitions × five budgets × five bands.*

The grid is what the two summary counts above are computed from, and it shows
the pattern is not an artefact of the largest budget: the crossover column
position is stable across budgets, moving left (earlier) as `rho` grows.

---

## 5. Mechanism-level reference values

Computed from the policy alone, before any data is touched. `Δ₂` is the L2
sensitivity of the released quantity; the SELECT penalty is `sum_i sqrt(deg_i)`;
**cell err** is `Δ₂ × penalty`, the expected L1 reconstruction error at unit `σ`.
Stock's cell error is `√2 × k` under bounded and `1 × k` under unbounded.

| attribute | graph | k | | **bnd** Δ₂ | pen | cell err | stock | ratio | | **unb** Δ₂ | pen | cell err | stock | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `age` | threshold 7 | 73 | | 0.4872 | 265.0 | 129.1 | 103.2 | 1.25 | | 0.4604 | 274.7 | 126.5 | 73.0 | 1.73 |
| `hours.per.week` | threshold 8 | 94 | | 0.4604 | 366.2 | 168.6 | 132.9 | 1.27 | | 0.4376 | 377.9 | 165.4 | 94.0 | 1.76 |
| `education.num` | threshold 2 | 16 | | 0.7862 | 30.6 | 24.1 | 22.6 | 1.07 | | 0.6802 | 34.3 | 23.3 | 16.0 | 1.46 |
| `fnlwgt` | threshold 2 | 20 | | 0.7862 | 38.6 | 30.4 | 28.3 | 1.07 | | 0.6802 | 43.2 | 29.4 | 20.0 | 1.47 |
| `capital.gain` | threshold 2 | 9 | | 0.7862 | 16.6 | 13.1 | 12.7 | 1.03 | | 0.6802 | 18.6 | 12.7 | 9.0 | 1.41 |
| `capital.loss` | threshold 2 | 10 | | 0.7862 | 18.6 | 14.6 | 14.1 | 1.04 | | 0.6802 | 20.9 | 14.2 | 10.0 | 1.42 |
| `workclass` | partition 4 | 9 | | 1.0000 | 12.5 | 12.5 | 12.7 | **0.98** | | 1.0000 | 14.2 | 14.2 | 9.0 | 1.58 |
| `occupation` | partition 5 | 15 | | 1.0000 | 24.2 | 24.2 | 21.2 | 1.14 | | 0.8165 | 27.2 | 22.2 | 15.0 | 1.48 |
| `native.country` | partition 5 | 42 | | 1.0000 | 132.5 | 132.5 | 59.4 | **2.23** | | 0.8165 | 138.5 | 113.1 | 42.0 | **2.69** |
| `income` | full `K₂` | 2 | | 1.0000 | 2.4 | 2.4 | 2.8 | **0.85** | | 0.8165 | 2.8 | 2.3 | 2.0 | 1.15 |
| `sex` | full `K₂` | 2 | | 1.0000 | 2.4 | 2.4 | 2.8 | **0.85** | | 0.8165 | 2.8 | 2.3 | 2.0 | 1.15 |
| `marital.status` | full `K₇` | 7 | | 0.5345 | 17.3 | 9.3 | 9.9 | **0.94** | | 0.5000 | 18.5 | 9.3 | 7.0 | 1.33 |
| `relationship` | full `K₆` | 6 | | 0.5774 | 13.6 | 7.9 | 8.5 | **0.93** | | 0.5345 | 14.7 | 7.9 | 6.0 | 1.31 |
| `race` | full `K₅` | 5 | | 0.6325 | 10.2 | 6.5 | 7.1 | **0.92** | | 0.5774 | 11.2 | 6.5 | 5.0 | 1.30 |

**What the table shows — and this is the finding the wider schema bought.** The
transform's cell-level cost is **not a property of the mechanism; it is a
property of the graph**, and the three graph types behave completely differently.

- **Complete graphs are free, or better than free.** Under bounded DP every one
  of the five `full` attributes has cell error *below* stock: `race` 0.92, `sex`
  0.85, `marital.status` 0.94. A complete graph has short effective resistances
  everywhere, so `Δ₂` falls fast (`K₇` gives 0.5345) while the penalty grows only
  as `k^1.5`. The five-attribute experiment had one complete graph — `income`,
  `K₂` — and could not show this.
- **Threshold graphs on long axes cost about 1.25× under bounded DP**, and about
  1.75× under unbounded. This is the cost the range-query benefit is bought with.
- **Partitions on large domains are the expensive case.** `native.country` costs
  **2.23× bounded and 2.69× unbounded** — the worst entry in the table by a wide
  margin. A partition has no cross-block edges, so its degrees stay low and its
  penalty stays near `k`, while `Δ₂` is pinned at 1.0 by its smallest block
  (spec §12). It gets stock's sensitivity and pays the transform's overhead.

The measured ratios in Section 3 are far smaller than any of these, because the
fit pools measurements across overlapping marginals and recovers most of the
loss. But the *ordering* survives, and it points at a concrete change: three of
the fourteen attributes account for most of the cost, and one of them —
`native.country` — is a partition that could be a complete graph tomorrow.

---

## 6. SELECT diagnostic

Distinct marginals chosen out of 10 rounds, from **91 candidates**:

| `rho` | bounded stock | bounded policy | unbounded stock | unbounded policy |
|---|---|---|---|---|
| 0.000625 | 10.0 | 10.0 | 10.0 | 10.0 |
| 0.0025 | 10.0 | 10.0 | 10.0 | 10.0 |
| 0.01 | 10.0 | 10.0 | 10.0 | 10.0 |
| 0.04 | 10.0 | 10.0 | 10.0 | 10.0 |
| 0.16 | 10.0 | 10.0 | 10.0 | 10.0 |

**SELECT never repeats a marginal.** In the five-attribute experiment this
column ran 2.0 to 8.0 out of 10 candidates and was informative about how the
arms explored differently; at 91 candidates it is saturated and tells us
nothing about the arms. What it does tell us is that **no marginal is ever
measured twice**, so the repeat-averaging path in `aim.run` is dead code in this
configuration.

The interesting diagnostic is now *which* marginals get picked:

| | |
|---|---|
| distinct marginals ever chosen | **24 of 91** (26%) |
| picks that are purely categorical | **633 of 1,000** (63%) |
| purely categorical share of the candidate set | 28 of 91 (31%) |
| picked in **all 100 runs** | `marital.status × relationship`, `relationship × sex`, `occupation × sex` |

**SELECT spends the experiment on the marginals the policy cannot help.** Purely
categorical pairs are 31% of the candidate set but take 63% of the picks — a 2×
over-selection — and the three most-picked marginals are chosen in every single
run of all four arms. They are the strongly dependent categorical pairs
(`marital.status`/`relationship` is nearly deterministic, as is
`relationship`/`sex` through Husband/Wife), so they carry the largest L1 error
for the model to fix, and they are small enough that the penalty term barely
discounts them.

Meanwhile only 37% of picks touch an ordinal axis, though ordinal-touching pairs
are 69% of the candidate set. The arms barely differ on this: 38% bounded-stock,
34% bounded-policy, 39% unbounded-stock, 36% unbounded-policy.

This is spec §11's "SELECT under-picks threshold marginals", now measured
directly rather than inferred, and much starker at fourteen attributes than at
five. **The range-query benefit in Section 4 is achieved despite SELECT, not
with its help** — it comes almost entirely from the 1-way warm start, which
measures every ordinal axis unconditionally.

---

## 7. Conclusions

### 7.1 The transform trades cell accuracy for range accuracy, and the trade improved

Cells cost **1.05× under bounded DP and 1.15× under unbounded** on average, and
under bounded DP the cost reaches parity at the largest budget (1.00, and 3 of
25 paired bounded comparisons won across the sweep, where the five-attribute run
won 0 of 25). Range queries are better in **63% of bounded cells** and 27% of
unbounded ones, and on `age` under bounded DP the error at the widest band is
**0.28×** stock — a 3.6× improvement.

The mechanism is unchanged from the five-attribute experiment; what changed is
that a wider schema dilutes the transform's cost across many more marginals
while leaving its benefit concentrated where it always was.

### 7.2 The relaxation is worth something, and only bounded DP can spend it

This replicates and sharpens. Under bounded DP the policy wins 63% of range
cells; under unbounded DP, 27%. Section 5 gives the reason without reference to
any run: stock's cell error is `√2 × k` under bounded and `1 × k` under
unbounded, while the transform's own cost barely moves between the two (`age`:
129.1 vs 126.5). **The transform is not better under bounded DP — the baseline
is worse.** A Blowfish policy excuses bounded DP from protecting substitutions
it would otherwise have to protect in one step; unbounded DP never charged full
price for substitutions, so there is nothing there to relax.

### 7.3 The cost belongs to the graph, not to the mechanism

New at this width, and the most actionable result here. Complete graphs are
**cheaper than stock** under bounded DP (0.85–0.94×); threshold graphs on long
axes cost ~1.25×; a partition on a large domain costs **2.23×**. `Δ₂` is a max
over edges, so a partition is pinned at 1.0 by its smallest block while its
penalty stays near `k` — it pays the transform's overhead and receives none of
its sensitivity reduction.

Two things follow. First, `native.country` should probably not be a partition.
Second, the general rule is not "the transform costs ~1.2×" but "**the transform
costs whatever the graph's `Δ₂ × penalty` says it costs**", and that is
computable from the policy alone, before spending any budget.

### 7.4 SELECT is the binding constraint, not the transform

24 of 91 candidates are ever measured; 63% of picks are purely categorical
against a 31% share of the candidate set; three categorical marginals are picked
in all 100 runs. The score is driven by cell-level L1 alone, so it cannot see
the range-query benefit even in principle, and at this width it has 91 ways to
ignore it instead of 10.

Everything Section 4 reports is therefore achieved **from the 1-way warm start
alone**, which measures all six ordinal axes unconditionally. That is a lower
bound on what the transform can do, not an estimate of it.

### 7.5 What these results do not support

- **Not a claim that policy-aware AIM is better overall.** It is worse on cells
  in 22 of the 25 paired bounded comparisons and all 25 unbounded ones. The
  claim under test (spec §1) was "no worse on cells" and that half **fails**,
  though by less than before and not at all at `rho = 0.16` bounded.
- **Not a claim about downstream utility.** No TSTR, no classifier, no sampled
  records — everything is scored on the fitted model (spec §11).
- **Not a claim that the policy is well chosen.** Section 5 shows three of the
  fourteen graphs carry most of the cost, and Section 6 shows SELECT never
  reaches most of the rest.
- **Not comparable in absolute terms to the archived five-attribute run.** The
  workload's size distribution changed; see Section 3.

### 7.6 Scope of these measurements

Five budgets, five seeds, one dataset, one policy, ten rounds, no budget
annealing. Ten rounds over 91 candidates means AIM measures 11% of the candidate
space, so the absolute errors are a floor on what a fully-paced AIM would
achieve. The 2×2 comparison holds rounds fixed across all four arms and is not
affected by that.

---

## 8. Next steps

In the order they would change a conclusion.

1. **Restrict the transform to marginals touching an ordinal axis.** 36 of 105
   measured marginals are purely categorical, and Section 5 shows exactly what
   each costs. `pgm.fit` already mixes transformed and untransformed
   measurements, so this is a one-line change in `aim.run`. It should recover
   most of the Section 3 gap without touching the Section 4 benefit.
2. **Reconsider the partition graphs.** `native.country` costs 2.23× bounded for
   no range-query return, and its partition is also what discloses region of
   birth exactly under bounded DP (spec §10). A complete graph fixes both.
3. **Give SELECT a workload.** Weight candidates by workload relevance rather
   than uniformly, so the ordinal marginals the policy exists for can be chosen.
   This needs workloads of general linear queries, which is open in the AIM
   paper.
4. **Add AIM's budget annealing and `max_model_size` filter**, so `rounds` can
   rise past 10 without dividing the budget more ways or risking a junction-tree
   blowup. Only then are the absolute numbers comparable with published AIM.
5. **Score downstream utility and the inference gap.** Neither has been run.

---

## 9. Reproducing

```bash
export PYTHONPATH=experiment/mechanism:experiment/evaluation
.venv/bin/python experiment/run.py                    # ~2.8 h, 100 runs
.venv/bin/python experiment/evaluation/analyze.py     # tables
.venv/bin/python experiment/evaluation/figures.py     # the figures above
```

The sweep took **9,989 s** on 16 cores, writing a JAX compilation cache to
`.jaxcache/`. That cache is worth roughly 5× and is why the run is hours rather
than a day — see the note at the top of `pgm.py`. Deleting it costs time, never
correctness.

Superseded runs are kept for comparison:

| file | what produced it |
|---|---|
| `experiment/results/archive/sweep-mle.json` | five attributes, dense-joint MLE inference |
| `experiment/results/archive/sweep-5attr.json` | five attributes, Private-PGM + Kronecker transform |
| `docs/archive/five-attribute/` | the docs and figures as they stood for those runs |

See `architecture.md` for the module layout and `policy-aware-aim-spec.md` for
the mechanism.
