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
  policy graph. The policy is threshold θ=7 on `age`, θ=8 on `hours.per.week`,
  θ=2 on `education.num`, a 4-block partition on `workclass`, full protection
  on `income`. Full definition in [the spec](policy-aware-aim-spec.md#4-the-policy).

**100 runs** — 5 zCDP budgets × 4 arms × 5 seeds, 1,215s. All four arms run the
same five seeds at each budget, so every comparison is paired.

Inference is **Private-PGM** (mirror descent over the marginal polytope), at
1,000 iterations per round — enough that all four arms are converged, which
`bounded-policy` needs and the others do not (spec §12).

Raw output: `experiment/results/sweep.json`. Reproduce with
`python experiment/evaluation/analyze.py`.

---

## 2. What is being measured

Each run produces a **fitted graphical model** over the same
`73 × 94 × 16 × 9 × 2` domain as the real data, summing to the same 32,561
records. Both metrics compare marginals of it against marginals of the real
data; neither side is ever expanded into a joint histogram.

### Metric A — workload error, for cell-level accuracy

Project both down to each of the ten 3-way marginals (`C(5,3) = 10`) and take
the total absolute discrepancy, normalised by `n`:

```
workload error = mean over the 10 marginals of  ‖x_S − x̂_S‖₁ / n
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
`hours.per.week`, **136** on `education.num`. All fall out of one cumulative
sum — with `D = cumsum(x̂_a − x_a)` prefixed by zero, the error of `[lo, hi)` is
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
- **θ** is the policy threshold: `age` 7, `hours.per.week` 8,
  `education.num` 2.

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

Mean (sd) over 5 seeds, and the policy/stock ratio within each definition:

| `rho` | bounded stock | bounded policy | ratio | unbounded stock | unbounded policy | ratio |
|---|---|---|---|---|---|---|
| 0.000625 | 0.5842 (0.0103) | 0.6048 (0.0279) | 1.04 (0/5) | 0.5205 (0.0297) | 0.6464 (0.0188) | 1.24 (0/5) |
| 0.0025 | 0.4473 (0.0054) | 0.4875 (0.0123) | 1.09 (0/5) | 0.4016 (0.0162) | 0.5048 (0.0158) | 1.26 (0/5) |
| 0.01 | 0.3631 (0.0024) | 0.4031 (0.0048) | 1.11 (0/5) | 0.3441 (0.0048) | 0.3839 (0.0156) | 1.12 (0/5) |
| 0.04 | 0.3299 (0.0012) | 0.3326 (0.0013) | 1.01 (0/5) | 0.3234 (0.0022) | 0.3362 (0.0022) | 1.04 (0/5) |
| 0.16 | 0.3040 (0.0011) | 0.3180 (0.0008) | 1.05 (0/5) | 0.2530 (0.0007) | 0.3199 (0.0012) | 1.26 (0/5) |

For scale: resampling 32,561 records from the **true** joint, with no privacy
at all, costs 0.1420 on this metric.

**What the table shows.** The transform costs something on cells at every
budget, and how much depends on the privacy definition. Averaged over the five
budgets the policy/stock ratio is **1.06 under bounded DP** and **1.18 under
unbounded DP**; under bounded it never exceeds 1.11, under unbounded it reaches
1.26. The policy arm loses all 50 paired runs, so the sign of this cost is not
in question — only its size, and the size is what separates the two
definitions.

The mechanism-level explanation is in Section 5: the transform publishes many
more numbers than there are cells, and reading one cell means combining many of
them. What changes between the definitions is the *baseline* those extra
numbers are measured against — bounded DP's stock arm already carries √2
sensitivity, unbounded DP's carries 1.

---

## 4. Metric B — range error

### 4.1 Absolute error against width, `rho = 0.16`

![Range error on age, by interval width](figures/range-age.svg)

![Range error on hours.per.week, by interval width](figures/range-hours.svg)

*Mean error in records at the largest budget. Same colour and dash scheme as
above.*

`age`, `rho = 0.16`, mean records of error:

| arm | 1–2 | 3–5 | 6–10 | 11–20 | >20 |
|---|---|---|---|---|---|
| bounded stock | 10.8 | 18.2 | 28.6 | 44.5 | 57.3 |
| bounded policy | 13.4 | 22.0 | 25.5 | 26.8 | 26.1 |
| unbounded stock | 9.0 | 17.5 | 29.5 | 47.8 | 67.4 |
| unbounded policy | 14.2 | 20.0 | 21.1 | 24.7 | 25.3 |

`hours.per.week`, `rho = 0.16`:

| arm | 1–2 | 3–5 | 6–10 | 11–20 | >20 |
|---|---|---|---|---|---|
| bounded stock | 9.5 | 15.3 | 21.8 | 27.8 | 35.4 |
| bounded policy | 11.8 | 17.6 | 20.2 | 21.1 | 21.5 |
| unbounded stock | 7.0 | 11.8 | 17.7 | 26.9 | 37.5 |
| unbounded policy | 12.3 | 18.2 | 23.3 | 26.7 | 26.1 |

**What the tables show.** Both policy arms trade the narrow bands for the wide
ones. On `age` at this budget stock error grows about 5.3× across the bands
(10.8 → 57.3 bounded) while the policy arm grows 1.9× and then flattens
(13.4 → 26.1); on `hours.per.week` stock grows 3.7× against the policy arm's
1.8×. The policy arm's error is close to **flat from the 6–10 band onwards** —
26.8 and 26.1 records for `age` bounded at widths 11–20 and >20 — which is the
prefix-sum behaviour §9.1 of the spec predicts. The crossing point sits between
the 3–5 and 6–10 bands in all four `age` arms.

### 4.2 Ratio against width, by privacy definition

![Range error ratio, policy / stock, within each privacy definition](figures/range-ratio-2x2.svg)

*Left panel bounded, right panel unbounded. Below the dashed line the policy arm
has lower error than stock under the same definition. `rho = 0.16`.*

**What the panels show.** Every line starts at its worst on the narrowest band
and improves from there, under both definitions — so the direction of the effect
is a property of what is released, not of the guarantee. The panels differ in
how far the lines drop, not in that they drop.

At this budget the fall is monotone in both panels for `age` (blue, 1.25 → 0.46
bounded) and `hours.per.week` (orange, 1.24 → 0.61 bounded); `education.num`
(green) barely moves under bounded DP, 0.98 → 0.87. Section 4.3 shows how much
of that is budget-specific.

### 4.3 Every budget × every width band

![Range error ratio grid](figures/range-ratio-grid.svg)

*One cell per attribute × privacy definition × budget × width band — 140 in
all. Blue where the policy arm has lower error than stock under the same
definition, orange where it is higher, deeper colour further from parity. The
number is the ratio. Blank cells: `education.num` has 16 values, so no interval
is wider than 20.*

**What the grid shows.** Four patterns, none of which depends on picking a
budget. Each row of a panel is one curve; there are 30 of them.

1. **The narrowest band is the worst one in 27 of 30 curves**, and the widest
   band beats the narrowest in **29 of 30**. The transform's advantage improves
   off the left edge almost without exception. Counting cells below parity:
   `age` 16/25 bounded and 12/25 unbounded, `hours.per.week` 10/25 and 5/25,
   `education.num` 15/20 and 8/20.
2. **The improvement is close to monotone — 24 of 30 curves fall throughout.**
   All six exceptions are `education.num` bounded, where the 11–20 band on a
   16-value domain holds only near-whole-domain queries, which both arms answer
   against the same fixed total.
3. **The bounded panels are bluer than the unbounded ones.** Comparing the same
   attribute-budget-band cell across the two definitions, **the bounded ratio is
   better in 60 of 70 cells.**
4. **`education.num` behaves differently from the other two**, and its θ is 2
   against 7 and 8. Under bounded DP it is below parity in 15 of 20 cells but
   never dramatically — its best is 0.60, against 0.28 for `hours.per.week`.
   Every one of its bounded curves is U-shaped, bottoming at 6–10 and rising
   again by 11–20.

Exact values including paired seed counts: `python experiment/evaluation/analyze.py`.

---

## 5. Mechanism-level reference values

Computed from the policy alone, before any data is touched. `Δ₂` is the L2
sensitivity of the released quantity; the SELECT penalty is
`sum_i sqrt(deg_i)`; cell error is `Δ₂ × penalty`, the expected L1
reconstruction error at unit `σ`.

| attribute | k | | **bounded** edges | Δ₂ | penalty | cell err | | **unbounded** edges | Δ₂ | penalty | cell err |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `age` | 73 | | 484 | 0.4872 | 265.0 | 129.1 | | 556 | 0.4604 | 274.7 | 126.5 |
| `hours.per.week` | 94 | | 717 | 0.4604 | 366.2 | 168.6 | | 810 | 0.4376 | 377.9 | 165.4 |
| `education.num` | 16 | | 30 | 0.7862 | 30.6 | 24.1 | | 45 | 0.6802 | 34.3 | 23.3 |
| `workclass` | 9 | | 11 | 1.0000 | 12.5 | 12.5 | | 16 | 1.0000 | 14.2 | 14.2 |
| `income` | 2 | | 2 | 1.0000 | 2.4 | 2.4 | | 3 | 0.8165 | 2.8 | 2.3 |

Corresponding stock values: `Δ₂ = √2` and penalty = `k` under bounded,
`Δ₂ = 1` and penalty = `k` under unbounded.

**What the table shows.** These are computed from the policy alone, so they
predict the cell-level cost before any run. Dividing policy cell error by stock
cell error gives the expected ratio: on `age`, **1.25 under bounded** against
**1.73 under unbounded**; on `education.num`, 1.06 against 1.46. The measured
ratios in Section 3 are smaller than both — the fit pools measurements across
overlapping marginals and recovers some of the loss — but the ordering between
the two definitions is the same, and it comes entirely from the stock baseline:
√2 × k versus 1 × k.

The row that isolates it: `age` releases **484 edge weights bounded and 556
unbounded to encode 73 cells**, at `Δ₂` of 0.4872 and 0.4604. The transform's
own cost barely moves between definitions (129.1 vs 126.5). What moves is what
it is being compared against.

---

## 6. SELECT diagnostic

Distinct marginals chosen out of 10 rounds — recorded because the two arms may
not explore the same candidates.

| `rho` | bounded stock | bounded policy | unbounded stock | unbounded policy |
|---|---|---|---|---|
| 0.000625 | 2.0 | 2.0 | 2.4 | 2.0 |
| 0.0025 | 3.0 | 2.0 | 3.6 | 2.2 |
| 0.01 | 4.0 | 3.0 | 5.0 | 3.8 |
| 0.04 | 5.0 | 5.0 | 5.0 | 5.0 |
| 0.16 | 6.0 | 5.0 | 8.0 | 5.0 |

**What the table shows.** The policy arms explore fewer distinct marginals than
their stock counterparts at every budget but one — most visibly 8.0 against 5.0
under unbounded DP at `rho = 0.16`. The generalised SELECT penalty is larger for
transformed marginals, which steers budget away from them. Some part of the
cell-level gap in Section 3 may therefore be selection behaviour rather than the
transform itself; these two metrics cannot separate the two.

**This diagnostic also earned its keep as a correctness check.** At 300 mirror
descent iterations per round the `bounded-policy` arm never fits
`hours.per.week × income` — one ground edge for 188 connected cells makes `Z`
ill-conditioned (spec §12) — so SELECT re-picked it in all 10 rounds of all 5
seeds and this column read **1.0**, while the 3-way error read 58% worse than at
convergence. Nothing else in the output looked wrong. The sweep is run at 1,000
iterations, where all four arms are converged.

---

## 7. Conclusions

### 7.1 The transform trades cell accuracy for range accuracy

This holds under **both** privacy definitions, so it is a property of what is
released, not of the guarantee.

It charges on cells because it publishes far more numbers than there are cells —
556 edge weights for 73 `age` cells — and reading one cell means combining many
of them, so their noise accumulates. It pays on ranges because each of those
numbers is individually quieter, and a wide interval reads enough of them for
that to dominate.

**The sign flip is the substantive result.** A mechanism that was uniformly
noisier would lose at every width; one uniformly better would win at every
width. Neither describes the 30 curves in the grid: in 27 of 30 the narrowest
band is the transform's worst, and in 29 of 30 the widest beats it. Error is
being *moved* from wide queries to narrow ones, which is what a threshold policy
is built to do.

### 7.2 The relaxation is worth something, and only bounded DP can spend it

This is what the 2×2 was added to test, and it is the clearest result here.

- **Cell cost**: 1.06× under bounded DP, 1.18× under unbounded (Section 3).
- **Range benefit**: the bounded ratio beats the unbounded ratio in **60 of 70**
  attribute × budget × band cells (Section 4.3).

The reason is what each baseline was already paying for. A Blowfish policy
relaxes obligations about **substitutions** — "you needn't hide age 30 from age
60":

| baseline | substitutions | room to relax |
|---|---|---|
| **bounded DP** | every pair `u→v` is one neighbour step, sensitivity √2 | **large** — drop the distant pairs |
| **unbounded DP** | none directly; a substitution is remove-then-add, two steps | **almost none** — already cheap |

Concretely on `age`: the stock arm's release carries sensitivity **√2 under
bounded DP but only 1 under unbounded**, while the policy arm's release carries
**0.4872 and 0.4604** — almost the same either way. The transform's own cost
barely moves between the definitions; what moves is the baseline it is measured
against, and bounded DP's is 1.41× noisier.

**A caveat that should be checked before it is relied on.** `policy.Graph`
attaches a bottom edge to *every* cell in the unbounded construction, so that
policy's neighbour relation appears to *contain* unbounded DP's — every
add/remove is a single step, plus nearby substitutions. If so the unbounded
policy arm is at least as private as unbounded stock rather than less, and the
usual "an equal-`rho` win is expected because Blowfish guarantees less" caveat
does not apply to it. This is an argument about privacy definitions, not a
measurement, and it should be checked against the Blowfish paper's formal
statement.

### 7.3 The two definitions differ structurally, not just in their baseline

Section 7.2 explains the gap by the baseline: bounded DP's stock arm is 1.41×
noisier, so the same transform looks better against it. That is real, but it is
not the whole story — **the two constructions also read different numbers.**

The textbook account of why range queries improve is that a range becomes a
*difference of two running totals*, so the interior cancels and error stops
growing with width. Whether that happens depends on the bottom edges, and the
two relations differ there by construction (`age`, θ=7, counting the non-zeros
of `W_G = q·P_G`):

| range width | stock reads | **bounded** reads | **unbounded** reads |
|---|---|---|---|
| 2 | 2 | 14 | 15 |
| 4 | 4 | 23 | 26 |
| 8 | 8 | **29** | 36 |
| 20 | 20 | **29** | 48 |
| 40 | 40 | **29** | 68 |

**Bounded saturates at 29 and stops growing** — the interior genuinely cancels,
leaving only the boundary. It has **one** ground edge, so nothing inside the
range touches it. **Unbounded keeps growing with width** because it has one
bottom edge per cell — 73 of them — and every one inside the range contributes,
reinstating exactly the per-cell reading the transform was meant to avoid.

So the unbounded arm's gain cannot come from reading fewer numbers; it reads
about as many as stock. It comes only from each number being quieter. The
bounded arm gets both effects, which is a second reason — independent of the
baseline — that it wins in 60 of 70 cells.

That the mechanism works at all in the idealised case is checkable: a pure path
graph with one grounded endpoint reproduces the suffix sums exactly, verified on
`education.num`.

### 7.4 What these results do not support

- **No claim about the crossover location.** Width bands are absolute
  (1–2 … >20) while θ is 7, 8 and 2, so the crossover falls in a different band
  per attribute and `education.num` has no band below its own threshold. That a
  threshold *exists* is supported; where it sits is not.
- **No quantitative model of the range gain.** The per-number-noise argument
  gives the direction, not the size. On `hours.per.week` the widest band reaches
  0.33–0.34, below its own `Δ₂` of ~0.44, which per-number noise alone cannot
  produce.
- **No attribution of the cell-level cost.** SELECT chooses somewhat different
  marginals in the two arms (Section 6), so part of the gap may be selection.
- **No cross-definition utility comparison.** Bounded and unbounded arms carry
  different guarantees; only within-definition ratios are meaningful.
- **Nothing about sampled output, downstream utility, or attack resistance.**

### 7.5 Scope of these measurements

Facts about what was and was not measured.

- Utility is scored on the **fitted model**, not on records sampled from it.
- Only **1-D** range queries were evaluated; no rectangle queries over
  attribute pairs.
- Width bands are **absolute** (1–2 / 3–5 / 6–10 / 11–20 / >20), identical for
  all three ordinal attributes, while θ is 7, 8 and 2.
- **5 seeds** per arm per budget.
- The workload (`metrics.THREE_WAY`) is used only for scoring. It does not
  reach the mechanism: SELECT weights every candidate equally.
- The policy transform is applied to **every** measured marginal when
  `use_policy` is set, including `workclass`, `income` and
  `workclass × income`, none of which is ordinal.
- Downstream utility (TSTR) and attack / inference-gap measurements were not
  run.

---

## 8. Next steps

In rough order of value per unit of effort.

1. **Settle the guarantee question in §7.2.** It decides whether the unbounded
   arm's range gains are "expected" or free, and it is a short formal check
   against the Blowfish paper rather than a new run.
2. **Stop transforming non-ordinal marginals.** `workclass`, `income` and
   `workclass × income` are transformed today at a predicted 1.52× cell cost
   with no range query ever asked of them. `pgm.fit` already mixes transformed
   and plain measurements, so this is a change in `aim.run`, not new theory.
3. **θ-normalised width bands and more seeds.** Strata of `[1, θ/2] … >4θ`
   would make the crossover *location* testable at all; 5 seeds cannot resolve
   it today.
4. **Search for a better strategy than `P_G⁻¹`.** The transformational
   equivalence permits *any* standard-DP mechanism on `(W_G, x_G)`; `P_G⁻¹` is
   the laziest choice, releasing 556 numbers to encode 73. A hierarchical
   strategy was checked and is **not** the answer — worse on cells and only
   marginally better at extreme widths — so this is genuine strategy selection.
5. **Close the two validity gaps**: score on sampled records rather than the
   fitted model, and freeze SELECT to a fixed schedule to remove the selection
   confound in Section 6.

---

## 9. Reproducing

```bash
export PYTHONPATH=experiment/mechanism:experiment/evaluation
.venv/bin/python experiment/run.py                    # ~20 min, 100 runs
.venv/bin/python experiment/evaluation/analyze.py     # tables
.venv/bin/python experiment/evaluation/figures.py     # the four figures above
```

Regression check: `rho = 0.04`, seed 0, `unbounded-stock`. `aim.py`'s smoke test
gives age-1way L1 `0.0309` and `(0,2,4)` L1 `0.2892`; `metrics.workload_error`
gives `0.3252`.

The previous inference implementation — a dense-joint weighted least squares by
exponentiated gradient descent — and the sweep it produced are kept at
`experiment/results/archive/sweep-mle.json` for comparison.

See `architecture.md` for the module layout and `policy-aware-aim-spec.md` for
the mechanism.
