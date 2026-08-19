# Policy-Aware AIM on the Adult dataset

> **Technical reference.** You do not need this document to understand or
> present the experiment. Start with the project [README](../README.md), the
> short [code walkthrough](architecture.md), and the simplified
> [results](experiment-results.md). This file preserves the formulas, privacy
> accounting, limitations, and exact regression values needed to audit changes.

Specification of the built system: a Blowfish-policy-aware variant of AIM, run
against stock AIM on the Adult census dataset under matched privacy budget.

This document describes what exists. Results are in `experiment-results.md`;
module layout and mechanics are in `architecture.md`.

### Contents

- [1. Objective and the claim under test](#1-objective-and-the-claim-under-test)
- [2. Background: AIM in one page](#2-background-aim-in-one-page)
- [3. Data and preprocessing](#3-data-and-preprocessing)
- [4. The policy](#4-the-policy)
- [5. The mechanism: P_G](#5-the-mechanism-p_g)
- [6. Algorithm](#6-algorithm)
- [7. Sensitivity](#7-sensitivity)
- [8. Experiment protocol](#8-experiment-protocol)
- [9. Metrics](#9-metrics)
- [10. Disclosure](#10-disclosure)
- [11. Known limitations](#11-known-limitations)
- [12. Appendix: reference values](#12-appendix-reference-values)

## 1. Objective and the claim under test

Build a variant of AIM whose privacy guarantee is a **Blowfish policy** rather
than standard differential privacy, and determine what that buys and what it
costs on real data.

**The claim under test:** at matched privacy budget, policy-aware AIM is
**no worse than stock AIM on cell-level marginal accuracy** and **measurably
better on range-shaped queries over ordinal attributes**.

The first half is a no-regression check, the second is the payoff. Both must be
reported.

Whether an equal-`rho` comparison is symmetric depends on the baseline the
policy is measured against, which is why the experiment runs both bounded and
unbounded DP (Section 8). Readings are in `experiment-results.md`; what they
mean is in `conclusions.md`.

## 2. Background: AIM in one page

AIM generates DP synthetic data by repeatedly measuring small marginals under
noise and fitting a model to the noisy answers. It never touches individual
records — only **marginals**, small cross-tabs. The real `workclass × income`
marginal is a 9×2 table of counts; that is the kind of object AIM measures.

```mermaid
flowchart LR
A["start<br/>uniform guess"] --> B["SELECT<br/>pick the most useful<br/>marginal to ask about"]
B --> C["MEASURE<br/>true counts,<br/>add calibrated noise"]
C --> D["UPDATE MODEL<br/>fold into one<br/>consistent estimate"]
D -->|"repeat while privacy budget remains"| B
D -->|"budget spent"| E["GENERATE<br/>sample synthetic records"]
```

The final GENERATE box is part of AIM conceptually. This repository stops at
the fitted model for evaluation and does not export the sampled records.

Over the published algorithm, AIM adds a cheap head start measuring all 1-way
marginals; a cap on candidate marginals that would make the model intractable;
a selection score weighing workload relevance against remaining budget; and
adaptive pacing that resizes rounds. **This implementation keeps the first and
the third, and fixes the round count instead of pacing adaptively.**

## 3. Data and preprocessing

Source: `dataset/adult.csv`, 32,561 records. **All fourteen attributes are
used**, and preprocessing is deterministic and identical across all four arms.

**The attribute set below is a specification, not a property of the mechanism.**
It lives in `mechanism/datasets/adult.py` as a column list; `data.load` turns
that into records plus a `Schema`, and every mechanism function takes the schema
as an argument. What follows is therefore the *reported instance* — the dataset
these results were measured on — rather than something the code is built around.
`datasets/adult5.py` is the archived five-attribute instance, kept as a
regression test.

The CSV has fifteen columns. One is dropped: `education`, which is exactly 1:1
with `education.num` — each of the sixteen labels maps to a single number and
back, verified on the data. Keeping both would add an axis that is a relabelled
copy of another, so every marginal touching the pair is degenerate and the 3-way
workload fills with entries that measure nothing. `education.num` is kept
because it is ordinal, which is what a threshold graph needs.

| # | attribute | meaning | domain | policy |
|---|---|---|---|---|
| 0 | `age` | age in years at census time | 73 (17–90) | threshold θ=7 |
| 1 | `hours.per.week` | hours worked per week | 94 (1–99) | threshold θ=8 |
| 2 | `education.num` | education level, ordinal (1=Preschool … 16=Doctorate) | 16 | threshold θ=2 |
| 3 | `workclass` | type of employer | 9 | partition ×4 |
| 4 | `income` | whether income exceeds $50K/yr | 2 | full |
| 5 | `fnlwgt` | census sampling weight | 20 bins | threshold θ=2 |
| 6 | `capital.gain` | capital gains, $/yr | 9 bins | threshold θ=2 |
| 7 | `capital.loss` | capital losses, $/yr | 10 bins | threshold θ=2 |
| 8 | `marital.status` | marital status | 7 | full |
| 9 | `occupation` | occupation | 15 | partition ×5 |
| 10 | `relationship` | role within the household | 6 | full |
| 11 | `race` | race | 5 | full |
| 12 | `sex` | sex | 2 | full |
| 13 | `native.country` | country of birth | 42 | partition ×5 |

The first five keep the indices they had in the five-attribute experiment
(`docs/archive/`), so the policy table and the ordinal axis list extend rather
than shift.

The implied joint is **9.41 × 10¹⁴ cells**. It is never formed anywhere: the
data is held as records, the model as a graphical model over the measured
cliques, and the policy transform as a Kronecker factorisation (§5.2) — all
three answer marginal queries without materialising the product of the domain.
**Inference runs to convergence** — checked, not assumed: the fit is unchanged
between 1,000 and 3,000 mirror-descent iterations (§12) — so nothing in the
comparison is confounded by optimisation error.

**Nothing in the mechanism now scales with the domain product.** Inference
carries potentials on the measured cliques; the transform is `O(E)` in the
product graph's edge list. The attribute count is a scope decision.

`income` is fully protected, not treated as a public label. Neither are `sex`
and `race`: all three carry complete graphs, which is standard-DP strength.

**Ordinal attributes are indexed by rank or by bin, not by raw value.** `age` is
missing 89 and `hours.per.week` is missing {69, 71, 79, 83, 93}, all single rare
points in the tail; ranking keeps those domains gap-free at k = 73 and 94. The
three genuinely continuous columns are binned by quantile. Either way one index
step is one *observed* value or one equal-count bin, which is all a threshold
graph asks: that the axis be ordered and adjacent values be close.

**`capital.gain` and `capital.loss` are 91.7% and 95.3% zero.** Zero gets its
own bin and the quantiles are taken over the non-zero part only. Pooling them
would put every non-zero value into two or three bins and discard the axis —
20 quantile bins over all of `capital.gain` collapse to three.

**The bin edges and the observed-value ranks are read off the private data.**
Both are unaccounted disclosures. They are small — quantiles of a 32,561-record
table — but not zero, and a deployment would take them from public domain
knowledge or pay budget for them. This is a property of the harness, not of the
mechanism; it is listed again in §11.

**`"?"` is a real category, not a missing value.** In `workclass`, the 1,836
people carrying it work fewer hours (31.9 vs 40.9 average) and skew lower-income
(89.6% vs 75.1% at ≤50K) — genuine reduced labour-force attachment, not random
missingness. It is grouped with `Without-pay` and `Never-worked` rather than left
as a singleton block (§4.1). `occupation` and `native.country` carry `"?"` too
and are treated the same way.

## 4. The policy

A Blowfish policy is a graph `G` per attribute, combined across attributes by
the graph Cartesian product. Two databases are neighbours if one record moves
along a single edge — so an edge `(u,v)` is a promise that values `u` and `v`
stay indistinguishable, and **more edges means stronger protection**. Three
graph types are in play:

| type | construction | meaning |
|---|---|---|
| **Full** | complete graph on the values | any two values indistinguishable — standard-DP strength. No useful notion of "nearby" to exploit. |
| **Threshold** | edges between values within `θ` | protection degrades with distance; graph distance is `⌈|u−v|/θ⌉`. |
| **Partition** | complete within each block, no edges across | within-block detail protected; block membership is not. See Section 10. |

Attributes combine by the graph Cartesian product: two cells are adjacent iff
they differ on exactly one axis, and that axis's two values are joined in its
own graph.

#### 4.1 Values used

The policy is declared per attribute alongside the encoding, in the dataset
spec. A partition is written as **named groups**, and both the value ordering
and the block boundaries are derived from them — they used to be two separate
literals that had to agree, and reordering one would have moved `Δ₂` with
nothing to catch it.

Which kind an attribute gets is decided by the attribute, not by taste:

- **threshold** — the axis is ordered and "nearby" means something, so
  protection can degrade with distance. This is the *only* kind that relaxes
  anything, and the only one a range query can exploit.
- **partition** — unordered, but with a coarsening that is safe to disclose.
  The block is published exactly (§10); the detail inside it is not.
- **full** — unordered with no safe coarsening, or small enough that any
  coarsening is the whole domain. Complete graph, standard-DP strength: nothing
  is relaxed and nothing is given up.

The protected attributes — `sex`, `race`, `marital.status`, `relationship`,
`income` — all take **full**. A partition on any of them would publish the
block, and for these there is no block that is safe to publish.

| attribute | type | parameter |
|---|---|---|
| `age` | threshold | θ = 7 — ages within 7 observed values indistinguishable |
| `hours.per.week` | threshold | θ = 8 |
| `education.num` | threshold | θ = 2 |
| `workclass` | partition | 4 blocks, below |
| `income` | full | `K₂` |
| `fnlwgt` | threshold | θ = 2 — within 2 of 20 equal-count bins |
| `capital.gain` | threshold | θ = 2 — within 2 of 9 bins |
| `capital.loss` | threshold | θ = 2 — within 2 of 10 bins |
| `marital.status` | full | `K₇` |
| `occupation` | partition | 5 blocks, below |
| `relationship` | full | `K₆` |
| `race` | full | `K₅` |
| `sex` | full | `K₂` |
| `native.country` | partition | 5 regions, below |

θ values lean wide rather than minimal: Blowfish range-query error scales as
`log³θ`, so doubling θ costs about 2.3× error for up to 2× the protection
width — not a 1:1 trade. The three binned axes take θ = 2 because their domains
are short: θ = 2 on 9 bins already spans half the axis.

**Blocks are contiguous index ranges**, which is what makes `Partition.blocks()`
derivable from the group lengths. The ordering is the concatenation of the
groups, so declaring the groups is the only thing needed.

**`workclass`, 4 blocks:**

| block | indices | values | records |
|---|---|---|---|
| Government | `[0,3)` | Federal-gov (960), State-gov (1,298), Local-gov (2,093) | 4,351 |
| Private | `[3,4)` | Private | 22,696 |
| Self-employed | `[4,6)` | Self-emp-not-inc (2,541), Self-emp-inc (1,116) | 3,657 |
| NotClearlyEmployed | `[6,9)` | Without-pay (14), Never-worked (7), ? (1,836) | 1,857 |

**`occupation`, 5 blocks** — by sector, so what is published is the sector:

| block | indices | values | records |
|---|---|---|---|
| Professional | `[0,3)` | Prof-specialty, Exec-managerial, Tech-support | 9,134 |
| AdminSales | `[3,5)` | Adm-clerical, Sales | 7,420 |
| BlueCollar | `[5,10)` | Craft-repair, Machine-op-inspct, Transport-moving, Handlers-cleaners, Farming-fishing | 10,062 |
| Service | `[10,13)` | Other-service, Priv-house-serv, Protective-serv | 4,093 |
| Unclear | `[13,15)` | ? (1,843), Armed-Forces (9) | 1,852 |

**`native.country`, 5 regions** — you may learn the region, not the country:

| block | indices | values | records |
|---|---|---|---|
| NorthAmerica | `[0,2)` | United-States, Canada | 29,291 |
| LatinAmerica | `[2,16)` | Mexico, Puerto-Rico, El-Salvador, Cuba, Jamaica, Dominican-Republic, Guatemala, Columbia, Haiti, Nicaragua, Peru, Ecuador, Trinadad&Tobago, Honduras | 1,401 |
| Europe | `[16,28)` | Germany, England, Italy, Poland, Portugal, Greece, France, Ireland, Yugoslavia, Hungary, Scotland, Holand-Netherlands | 521 |
| Asia | `[28,39)` | Philippines, India, China, Vietnam, Japan, Taiwan, Iran, Hong, Cambodia, Laos, Thailand | 671 |
| Unclear | `[39,42)` | ? (583), South (80), Outlying-US (14) | 677 |

**Singleton blocks are avoided where the data allows.** A block of one has no
edges, so its member is distinguishable from everything and fully exposed. `"?"`
is merged into an *Unclear* block in all three partitions for that reason, and
`Armed-Forces` (9 records) and `South` (80, ambiguous — conventionally South
Korea) go there rather than standing alone. `workclass`'s `Private` block is a
genuine singleton at 22,696 records; §12 records the Δ₂ = 1.0000 that follows,
and §10 explains why.

## 5. The mechanism: P_G

`P_G` is the **signed vertex–edge incidence matrix** of the policy graph: one
row per domain cell, one column per edge, carrying `+1` and `−1` at the two
cells the edge joins. The central result (Design paper, Theorem 4.1) is

> `W·x = W_G·x_G` where `x_G = P_G⁻¹·x` and `W_G = W·P_G`

Running a standard-DP mechanism on `(W_G, x_G)` yields the Blowfish guarantee
on `(W, x)`. The transform is lossless; all error comes from the noise. The
minimum-norm right inverse is `P_G⁻¹ = P_Gᵀ(P_G P_Gᵀ)⁻¹` (Design paper,
Lemma 4.8).

#### 5.1 The bottom vertex, and the two neighbour relations

The graph carries an extra vertex `⊥` meaning "this record is absent". A
bottom-edge contributes a column with a single `+1` rather than a `+1/−1` pair,
and `⊥` itself carries no row, so its level is pinned at zero.

**How many bottom edges exist is the whole difference between the two privacy
definitions**, and it is the only thing `policy.Graph` branches on:

| | bottom edges | `n` | raw-marginal sensitivity |
|---|---|---|---|
| **unbounded** | one per **cell** | measured, not public | 1 |
| **bounded** | one per connected **component** | fixed and public | √2 |

- **unbounded** is the Design paper's **Case I**: a record may appear or vanish
  anywhere, so every cell needs its own edge to `⊥`. `n` is exactly what
  differs between neighbours, so `aim.py` measures it. Every cell also gains a
  direct shortcut to ground, which prevents levels accumulating along an
  ordinal axis (Section 9.1).
- **bounded** grounds one vertex per connected component — the fewest edges
  that keep `L` invertible. Records move rather than appear, so the ground
  edges are a mathematical device rather than a neighbour move, and `Δ₂` is
  taken over the policy edges only.

Either way `P_G P_Gᵀ = L_graph + D_ground` is positive definite, so nothing has
to be grounded by hand and there is no per-component bookkeeping.

**Stock AIM is the special case where the only edges are the bottom ones.**
Then `L = I`, `Z = I`, `Δ₂ = 1`, and the SELECT penalty collapses to the cell
count — the transform reduces to the identity exactly. This is the strongest
available correctness test on the machinery.

#### 5.2 Representation — an explicit edge list

The product graph is materialised as an **explicit edge list**. `P_G` itself is
never built: every operation is a gather or scatter over the edge list, so
`transform` is `z[U] − z[V]` and its adjoint is a pair of `bincount`s.

**`L` is not built either, and neither is `L⁻¹`.** The Cartesian product's
Laplacian is a Kronecker *sum* of the per-attribute Laplacians, so it
diagonalises in the product of their eigenbases:

> `L_graph = (⊗ₐ Qₐ) · diag(Σₐ λₐ) · (⊗ₐ Qₐ)ᵀ`

and the bottom edges are the only thing added on top. Under **unbounded** that
is `L = L_graph + I`: the spectrum shifts by one, `λ_min = 1` exactly, and
`Z = L⁻¹` is diagonal in the same basis. Under **bounded** it is
`L = L_graph + EEᵀ` with `E` holding one indicator column per connected
component — diagonal plus rank `c` in the eigenbasis, where the diagonal is
singular on exactly the `c` null modes, there being as many components as zero
eigenvalues. Block-eliminating the invertible part returns it to diagonal plus
rank `2c`.

Either way `Z` is `diag(d) + G Hᵀ` in the eigenbasis, held in
`O(k·c + Σₐ kₐ²)` instead of `k²`. Applying `Z`, taking its diagonal, and
computing the effective resistances are all contractions against the per-axis
eigenvectors. `Kron` in `policy.py` is checked against a materialised `L⁻¹` for
every marginal and both relations, agreeing to ~1e-13.

What remains is `O(E)`: the edge list, and the released vector, are one number
per edge.

The condensed statement above is what the specification needs. **What a
Kronecker sum is, why the Cartesian product produces one, and why a sparse
factorisation or a randomised sketch is not an acceptable substitute** are in
[`kronecker-sum.md`](kronecker-sum.md).

Graphs are **data independent**: they depend only on the policy, so building
them costs no privacy budget and they can be cached freely.

## 6. Algorithm

```mermaid
flowchart LR
A["SELECT<br/>same mechanism,<br/>generalised penalty<br/><i>one term changes</i>"]
      --> B["MEASURE<br/>transform -> noise<br/><b>policy applies here</b>"]
B --> C["UPDATE MODEL<br/>residual taken in edge space<br/><i>where the noise is</i>"]
C --> D["GENERATE<br/><i>unchanged</i>"]
```

#### 6.1 MEASURE — the structural change

Stock AIM releases the marginal itself. Under a policy the released quantity is
`x_G = P_G⁻¹x` — **weights on the policy graph's edges, not counts on its
cells** — and the noise goes there, where it stays isotropic.

```
if no policy:  release  x   + N(0, sigma * Delta_stock)   # 1 unbounded, sqrt(2) bounded
else:          release  x_G + N(0, sigma * Delta_2(G))
```

**The measurement is never reconstructed back to cell space.** Not because the
estimate would differ — for a single marginal it would not. Least squares in
edge space solves `(AᵀA)·pred = Aᵀy` with `A = P_G⁻¹`, and since `AᵀA = Z` that
reduces to `pred = P_G y`: the reconstruction is exactly what the fit already
computes implicitly.

The reason is the **weighting**. Measurements are pooled by a single scalar
`1/scale²` each, which is only valid if the noise within a measurement is even
across its entries. On the edges it is. Reconstructed to cells it is not —
the covariance becomes `P_G P_Gᵀ`, unequal and correlated, and one scalar can
no longer describe it. Staying in edge space gets the same estimate *and* keeps
the pooling valid, so the model's prediction is pushed into edge space to meet
the measurement rather than the reverse.

Every record contributes a count of one to exactly one cell, so a whole
marginal costs the same as a single cell would. That is why AIM measures entire
marginals, and why the shape of the marginal does not affect the noise level.

#### 6.2 SELECT — one term generalised

AIM's quality score, equation (1):

> `q_r = w_r ( ‖M_r(D) − M_r(model)‖₁ − √(2/π)·σ·n_r )`

The first term is how badly the current model explains marginal `r`. The second
is what measuring it would cost anyway — `√(2/π)·σ` is the expected absolute
error of one Gaussian draw and `n_r` is the cell count — so it discounts
marginals large enough for the noise to swamp the gain. All workload weights
are 1 here.

Under a policy the released quantity is `x_G`, so the penalty must reflect the
actual reconstruction error of the strategy `A_r = P_G⁻¹`:

```
stock:   penalty = n_r
policy:  penalty = sum_i sqrt( inv(A_r^T A_r)[i,i] )
```

Since `A_rᵀA_r = Z·P_G P_Gᵀ·Z = Z`, its inverse is `L` and the diagonal is the
vertex degree, so the policy penalty is `sum_i sqrt(deg_i)` — computable
directly from the edge list. It collapses to the cell count when the only edges
are the bottom ones, so stock is again the special case.

**Score sensitivity.** Adding or removing a record moves one cell by 1, so one
L1 term moves by 1. A policy also admits substitution along a graph edge, which
moves two cells by 1 each. Hence `Δ = 1` stock, `Δ = 2` under a policy.

#### 6.3 Inference

Weighted least squares over all measurements so far, by **Private-PGM**
(McKenna, Sheldon, Miklau, ICML 2019) — mirror descent over the marginal
polytope, from a uniform start. The model is carried as potentials on the
measured cliques, so `log(model)` stays inside the span of those marginals and
the working representation grows with what has been measured rather than with
the domain.

Under a policy the residual is taken **in edge space, where the noise is**, and
mapped back to cells by `(P_G⁻¹)ᵀ`. A marginal with no graph is a stock
cell-space measurement, so both kinds mix in one fit. Measurements are weighted
by `1/scale²`, so the warm start and later rounds combine correctly despite
carrying different noise levels.

Repeated measurements of the same marginal are averaged; averaging `k`
equal-variance measurements divides the noise by `√k`.

#### 6.4 Budget

Tracked in **zCDP** throughout. The Gaussian mechanism with noise scale `σ`
costs `rho = 1/(2σ²)`; the exponential mechanism with parameter `ε` costs
`rho = ε²/8`.

| step | share |
|---|---|
| warm start — every 1-way marginal, plus the record count `n` when it is not public | 10%, split equally over the releases: **15** under unbounded DP, **14** under bounded |
| each round — SELECT | 45% / `rounds` |
| each round — MEASURE | 45% / `rounds` |

Budget accounting is otherwise unchanged from AIM: it writes the Gaussian
mechanism as `f(D) + σ·Δ(f)·N(0,I)`, so `σ` multiplies sensitivity and the zCDP
cost is already sensitivity-agnostic. Only the noise scale changes.

## 7. Sensitivity

Neighbouring databases differ by exactly one column of `P_G`, so for a released
quantity `x_G` the L2 sensitivity is

> `Δ₂ = max over edges e of ‖P_G⁻¹·P_G[:,e]‖₂` = max column L2 norm of `P_G⁻¹P_G`

Expanding one column, `‖P_Gᵀ Z c‖² = cᵀZc` — the edge's **effective
resistance**. It is **independent of the data**, computable from the policy
alone at zero privacy cost, and cached per marginal shape.

**Δ₂ is not a quality measure.** It *falls* as θ grows while cell error
*rises*, because widening θ adds edges — and edges do two things at once. More
edges means more parallel paths to `⊥`, which lowers the effective resistance
and so lowers Δ₂. More edges also means literally more numbers to publish. You
cannot have one without the other.

Measured on `age`, varying θ (cell error is `Δ₂ × penalty`, from Section 6.2):

| θ | edges | Δ₂ | total variance | cell error |
|---|---|---|---|---|
| *stock* | *73* | *1.0000* | *73.0* | *73.0* |
| 1 | 145 | 0.7862 | 89.6 | 98.9 |
| 3 | 286 | 0.6104 | 106.6 | 116.4 |
| 7 | 556 | 0.4604 | 117.9 | **126.5** |
| 15 | 1,048 | 0.3384 | 120.0 | 129.5 |

Δ₂ calibrates noise per released number; it says nothing about how many numbers
are released — `age` publishes 556 instead of 73. Both factors enter the cell
error column above.

#### Reference values — 1-way marginals, as deployed

| attribute | k | edges | Δ₂ | SELECT penalty |
|---|---|---|---|---|
| `age` | 73 | 556 | 0.4604 | 274.7 |
| `hours.per.week` | 94 | 810 | 0.4376 | 377.9 |
| `education.num` | 16 | 45 | 0.6802 | 34.3 |
| `workclass` | 9 | 16 | 1.0000 | 14.2 |
| `income` | 2 | 3 | 0.8165 | 2.8 |

Edge counts include one bottom-edge per cell, so they exceed the policy graph's
own edge count by exactly `k`. Stock AIM's corresponding values are `Δ₂ = 1`
and penalty = `k` for every attribute.

**Always state the norm when quoting a gain.** Ratios in variance and in error
differ by a square root, and quoting one for the other overstates the result.
Report **error** ratios, matching the L1 metrics in Section 9, and label any
variance ratio explicitly.

## 8. Experiment protocol

| | |
|---|---|
| **four arms** | a 2x2: {bounded, unbounded} DP x {stock, policy}. Identical preprocessing, workload, hyperparameters and seeds throughout. *Varying one factor at a time is what separates the release from the privacy definition.* |
| **sweep rho** | five zCDP budget points, geometric ×4. *The gain is largest where noise dominates, so one mid-range rho can badly under- or over-sell it.* |
| **5 seeds** | per arm per budget. Both arms run the same seeds, so **every comparison is paired**. *Run-to-run variance in AIM is high enough that single-run numbers carry little information.* |
| **workload** | all 3-way marginals — **364** over 14 attributes, uniform weights. Matches AIM's own evaluation. |
| **candidates** | all 2-way marginals — **91** of them. Ten rounds reach at most 11% of the set; see §11. |
| **scored on** | the fitted model, not sampled records. See Section 11. |

4 arms × 5 budgets × 5 seeds = **100 runs**, about 3.5 hours.

#### 8.1 Budget points

Geometric ×4, centred so the middle point sits near `ε ≈ 1`, the region AIM's
own evaluation occupies. Conversion is `ε = rho + 2√(rho·ln(1/δ))` at
`δ = 10⁻⁹`, **for reference only — the experiment is run and reported in rho**.

| rho | 0.000625 | 0.0025 | 0.01 | 0.04 | 0.16 |
|---|---|---|---|---|---|
| ε @ δ=1e-9 | 0.23 | 0.46 | 0.92 | 1.86 | 3.80 |

#### 8.2 Hyperparameters

Identical across both arms.

| parameter | value |
|---|---|
| rounds | 10, fixed — no adaptive pacing |
| estimator | Private-PGM, mirror descent (`mbi.estimation.mirror_descent`) |
| fit iterations | 1,000 per round, 5,000 for the final fit — see §12 |
| step size | chosen by mbi's Armijo line search, not tuned here |
| warm start | all fourteen 1-way marginals plus `n`; each round re-fits from the previous round's potentials |
| budget split | Section 6.4 |
| seeds | 0–4 |

## 9. Metrics

Two metrics are computed, and deliberately only two: AIM's own cell-level
metric, and a range-query benchmark. The second is included because AIM has no
metric that is sensitive to ordinal structure, so a cell-wise measure alone
cannot detect what a threshold policy changes either way.

| metric | definition | source |
|---|---|---|
| **Workload error** | mean over all 364 3-way marginals of `‖x_S − x̂_S‖₁ / n` | **AIM** (McKenna et al., VLDB 2022) — its native metric, same 3-way workload |
| **Range error, by width** | `D = cumsum(x̂_a − x_a)`; error of `[lo,hi)` is `|D[hi] − D[lo]|`; averaged within width bands, over every interval on each ordinal attribute | **Blowfish Design paper** (Haney, Machanavajjhala, Ding, 2015) — range queries under threshold policies are its motivating workload |

Neither is invented for this project. AIM supplies the cell-level metric and
has none that can express what a threshold policy changes, so the range
benchmark comes from the Blowfish line the transform itself is taken from.

The first is the no-regression guardrail; a ratio below 0.9× would indicate a
bug in the sensitivity calculation rather than a result. The second is where a
threshold policy is expected to act.

#### 9.1 Why range queries should improve — and how much depends on the relation

The textbook picture is the **prefix-sum** one: if `P_G` held running totals, a
range query would be the difference of its two endpoints, the interior would
cancel, and error would be flat in the width of the range. A pure path graph
with one endpoint grounded does produce exactly that — verified against
`education.num`, where the edge weights come out as the suffix sums
`[32510, 32342, 32009, …]`.

**Whether this construction gets that behaviour depends on how many bottom
edges it has** (Section 5.1). For a range query `q`, the edges actually read are
those where `q[u] ≠ q[v]`. A policy edge qualifies only near the range boundary
— but **a bottom edge inside the range always qualifies**, since `q[u] − 0 = 1`
there. Counting non-zeros of `W_G = q·P_G` on `age` (θ=7):

| range width | stock reads | **bounded** reads | **unbounded** reads |
|---|---|---|---|
| 2 | 2 | 14 | 15 |
| 4 | 4 | 23 | 26 |
| 8 | 8 | **29** | 36 |
| 20 | 20 | **29** | 48 |
| 40 | 40 | **29** | 68 |

- **Bounded** has one ground edge for the whole component, so nothing inside a
  range touches it. The count **saturates at 29** and stops growing: the
  interior cancels and only the boundary is read, which is the textbook
  behaviour.
- **Unbounded** has one bottom edge per cell — 73 of them — so every cell inside
  the range contributes one. The count **keeps growing with width**,
  reinstating the per-cell reading the transform was meant to avoid. Its gain
  cannot come from reading fewer numbers; it reads about as many as stock.

What both share is that each released number is **quieter** — `Δ₂` of 0.4872
bounded and 0.4604 unbounded on `age`, against a stock arm at √2 and 1
respectively (Section 7).

The design implication is a direction, not a magnitude: narrow queries pay the
edge-count overhead without recovering it, while wide ones read enough quieter
numbers to offset it, so any advantage should appear only above some width. θ
sets the scale of that threshold but does not pin it.

**This reasoning is measurement-level only.** Utility is scored on the fitted
joint, and the fit pools ten rounds of measurements across overlapping
marginals in between, so nothing here predicts the measured ratios. It states
why a width threshold should exist at all.

#### 9.2 The benchmark

- **Exhaustive, no sampling.** Every interval on every ordinal attribute — all
  `k(k+1)/2` of them — from a single `cumsum`. Free of sampling variance.
- **Stratified by width**, into bands 1–2, 3–5, 6–10, 11–20, >20, and
  **never pooled**. The policy is worse on narrow intervals and better on wide
  ones, so a pooled average lets the two cancel and reports nothing. That sign
  flip, within one metric, is what the experiment is built to detect.
- **Reported as a ratio per stratum**, never as a single number.

#### 9.3 Diagnostic

Per-run count of distinct marginals SELECT chose, and the marginals themselves.
Not a utility metric — it exists because the generalised penalty is larger for
threshold marginals, so the two arms may not be exploring the same candidates,
which would confound the workload-error comparison.

**The count saturated when the schema widened.** With 91 candidates and 10
rounds SELECT cannot repeat, so every arm at every budget reads exactly 10 and
the column carries no information — where at five attributes it ran 2 to 8 and
caught a real convergence failure (§12). What replaced it as the useful reading
is the recorded `picked` list itself: which marginals are chosen, and whether
they touch an ordinal axis. On the fourteen-attribute sweep only 24 of the 91
candidates are ever chosen, and 63% of picks are purely categorical against a
31% share of the candidate set — see `experiment-results.md` §6.

## 10. Disclosure

A partition graph has no edges across blocks, so taken alone its blocks are
separate connected components — and records in different components are at
infinite graph distance, meaning block membership is disclosed exactly, in the
clear, at no budget. That is the one place a Blowfish policy gives up something
differential privacy never would.

**Whether it happens depends on the neighbour relation**, because that decides
whether the bottom edges are moves an adversary can make or only a device for
grounding `L`.

**Unbounded — it does not happen.** Every cell carries a bottom edge and
add/remove *is* a neighbour move, so `⊥` joins the whole graph. Two databases
differing in one record's `workclass` across a block boundary are not
neighbours directly, but are joined through `⊥` in two steps — a finite factor,
not an infinite one. Block totals cost budget like any other measurement.

| marginal | components without `⊥` | components with `⊥` |
|---|---|---|
| `workclass` | 4 | **1** |
| `occupation × native.country` | 25 | **1** |
| `age` | 1 | **1** |

**Bounded — it does happen.** `n` is public, so a record cannot appear or
vanish and the ground edges are not neighbour moves; `policy.Graph` excludes
them from `Δ₂` for exactly that reason. The neighbour relation is then the
policy edges alone, and those leave every partition axis split with no path
between the blocks. Block membership is disclosed exactly.

**Three attributes carry a partition — `workclass` (4 blocks), `occupation`
(5) and `native.country` (5) — and 39 of the 105 measured marginals are
affected**, against 5 of 15 in the five-attribute experiment. What is disclosed
is: employer sector, occupation sector, and region of birth.

| marginal shape | count | components under bounded DP |
|---|---|---|
| partition axis alone | 3 | 4, 5, 5 |
| partition × non-partition | 33 | 4 or 5 |
| `workclass × occupation` | 1 | **20** |
| `workclass × native.country` | 1 | **20** |
| `occupation × native.country` | 1 | **25** |

**Two partitions in one marginal multiply.** The Cartesian product of two
partition graphs has one component per pair of blocks, so a marginal over two
partitioned attributes discloses the *joint* block membership — which sector
*and* which region — exactly and for free. This is the sharpest form of the
disclosure and it is new at this width; the five-attribute experiment had only
one partitioned attribute and so could not exhibit it.

The remaining 66 marginals are connected. This is a property of pairing a
partition policy with bounded DP, not of the implementation, and it cannot be
mitigated by spending more budget. **If that disclosure is unacceptable, the
fix is at the policy layer, not the mechanism**: use a complete graph instead of
a partition (§4.1 already does this for the five protected attributes), or run
the unbounded relation, where `⊥` reconnects everything.

**Residual risk.** The policy still declines to protect *coarse* location on
threshold attributes — that is what it is for. An adversary learns age to
within roughly θ more easily than under standard DP. This is a property of the
policy, not of any implementation, and cannot be mitigated by spending more
budget. Quantifying it needs an inference-gap experiment, which has not been
run (Section 11).

## 11. Known limitations

**Utility is scored on the fitted model, not on sampled records.** Drawing
32,561 records from the *true* joint already costs 3-way L1 0.142 — about half
what the mechanism loses at the top of the budget range — so metrics on sampled
records would spend much of their range measuring the sampler. Two consequences:
the numbers are not directly comparable to published AIM figures, and the effect
of the transform is observed at MEASURE rather than on synthetic records, which
a real deliverable would be. AIM's own ablations suggest a constrained fit
compresses such differences by roughly 3×.

**The workload never reaches the mechanism.** `metrics.THREE_WAY` appears only
in `evaluation/`; nothing in `mechanism/` imports it. AIM's score is
`q_r = w_r(…)`, where `w_r` weights a candidate by its workload relevance —
here every `w_r` is 1, and the candidate set is all 91 2-way
marginals. So SELECT measures whatever the model currently explains worst, with
no channel through which "these are the queries I care about" could reach it.

**SELECT under-picks threshold marginals.** The generalised penalty is ~1.8×
larger for them, so budget steers away from exactly the attributes whose policy
was adopted for range-query quality. This is the same root cause as the item
above: the score is driven by cell-level error alone, so it cannot express the
range-query benefit even in principle. Fixing it properly requires workloads of
general linear queries — an open problem in the AIM paper. Section 9.3's
diagnostic records per-run marginal counts so the effect can be checked.

**The transform is applied where it cannot help, and widening the schema made
this much worse.** `use_policy` builds a graph for *every* measured marginal,
including ones with no ordinal axis at all — `race × sex`, `occupation ×
native.country`, `income` — where no range query is ever asked and the extra
released numbers buy nothing. Six of the fourteen attributes are ordinal, so
**36 of the 105 measured marginals (8 one-way + 28 two-way) are purely
categorical**, against 3 of 15 in the five-attribute experiment. Those three
cost 1.52× in cell accuracy there for no possible return; the same argument now
applies to a third of the candidate set.

`pgm.fit` already mixes transformed and untransformed measurements (a missing
`graphs[S]` leaves the query as the identity), so restricting the transform to
marginals touching an ordinal attribute needs only a change in `aim.run` — one
line, `graphs = {S: … for S in … if set(S) & ORDINAL}`. It is the single
highest-value change left, and it is **not done here**: the arms are meant to
differ in exactly one thing, and "policy everywhere" is the clean statement of
that. It should be the next experiment, not a silent edit to this one.

**Width strata are absolute, not θ-normalised.** The bands are the same for all
three ordinal attributes, but θ is 7, 8 and 2, so the predicted crossover falls
in a different band per attribute and `education.num` has no band strictly
below its own threshold. This is why the crossover *location* cannot be checked
against θ; strata of `[1, θ/2] … >4θ` would fix it, and need a re-run.

**Cross-marginal strategy coordination is unsolved.** Each marginal's
measurement is handled well in isolation; coordinating strategy and budget
across the many overlapping marginals AIM selects over a full run is open in
both source papers. Per-marginal strategies are used.

**Not measured.** Downstream utility (TSTR) and the attack / inference gap of
Section 10 were not run.

**Scale is no longer a memory question, but the round budget is a real
constraint.** Private-PGM carries potentials on the measured cliques rather than
the joint; nothing forms the joint at all; and §5.2's structured `L⁻¹` removed
the last cells × cells object. What remains is `O(E)`, the edge list and the
released vector — one number per edge — 419,243 across the 105 graphs the
sweep builds. That is why all fourteen attributes now run.

What did not scale with it is the number of rounds. There are **91 candidate
2-way marginals and 10 rounds**, so SELECT measures at most 11% of the candidate
set, against 100% in the five-attribute experiment. Budget is not annealed here
(§2), so raising `rounds` divides the same `rho` more ways rather than buying
coverage — the fix is AIM's adaptive pacing, which this implementation does not
have. Absolute errors should therefore be read as a floor on what AIM proper
would achieve at this width; the 2×2 comparison, which holds rounds fixed across
all four arms, is unaffected.

A second limit sits behind that one. Private-PGM's cost is the junction tree
over the measured cliques, and a dense enough set triangulates into something
far larger than its parts: at 10 measured 2-way cliques the tree is 0.5 MB, at
20 the median is 2.2 MB, at 28 it is 26 MB. Real AIM guards this with a
`max_model_size` filter over candidates, which is not implemented here.

**Fitting is compile-bound, not compute-bound.** At 14 attributes each
projection is an XLA program that is never reused, because the clique set
changes every round. `pgm.py` fixes this with a persistent compilation cache and
eager projections — 1,758 s → 99 s per run, with no change to any number. It is
recorded here because it is the reason the sweep is hours rather than a day, and
because it is the kind of thing that would otherwise look like a result.

## 12. Appendix: reference values

Unit tests and regression checks. All values reproduce exactly.

#### Dataset invariants — `data.py` self-test

```
n                = 32561
domain           = (73, 94, 16, 9, 2, 20, 9, 10, 7, 15, 6, 5, 2, 42)
                 = 9.413e14 cells                  # never formed
income           = [24720, 7841]                    # <=50K, >50K
workclass        = [960, 1298, 2093, 22696, 2541, 1116, 14, 7, 1836]
every attribute  : observed distinct values == declared domain size
age              : 73 distinct, 17..90 (89 absent), quartiles 28 / 37 / 48
hours.per.week   : 94 distinct,  1..99 ({69,71,79,83,93} absent), quartiles 40 / 40 / 45
education.num    : 16 distinct,  1..16, quartiles 9 / 10 / 12
capital.gain     : bin 0 holds 29,849 of 32,561 (91.7%); bins 1-8 hold 294..608
capital.loss     : bin 0 holds 31,042 of 32,561 (95.3%); bins 1-9 hold 137..221
fnlwgt           : 20 bins, 1,625..1,631 records each
```

#### Policy graphs — `policy.py` self-test

The five original attributes reproduce their five-attribute values exactly;
widening the attribute set cannot move them, because a 1-way graph depends only
on that attribute's own policy.

```
                    k    edges   D2 unb   D2 bnd   penalty
age                73      556   0.4604   0.4872     274.7
hours.per.week     94      810   0.4376   0.4604     377.9
education.num      16       45   0.6802   0.7862      34.3
workclass           9       16   1.0000   1.0000      14.2
income              2        3   0.8165   1.0000       2.8
fnlwgt             20       57   0.6802   0.7862      43.2
capital.gain        9       24   0.6802   0.7862      18.6
capital.loss       10       27   0.6802   0.7862      20.9
marital.status      7       28   0.5000   0.5345      18.5
occupation         15       33   0.8165   1.0000      27.2
relationship        6       21   0.5345   0.5774      14.7
race                5       15   0.5774   0.6325      11.2
sex                 2        3   0.8165   1.0000       2.8
native.country     42      258   0.8165   1.0000     138.5

# 2-way candidates: 91 of them.  Largest and smallest by cell count.
(0,1)   age x hours.per.week          6862 cells  104532 edges  D2 0.3444 / 0.3557
(1,13)  hours x native.country        3948         54324           0.4541 / 0.4893
(0,13)  age x native.country          3066         39120           0.4759 / 0.5157
(1,5)   hours x fnlwgt                1880         19678           0.4191 / 0.4436
(1,2)   hours x education.num         1504         15686           0.4191 / 0.4436
(0,2)   age x education.num           1168         11013           0.4367 / 0.4642
...
(11,12) race x sex                      10            35           0.5774 / 0.6547
(4,12)  income x sex                     4             8           0.7303 / 0.8660
```

**Every partition graph reaches Δ₂ = 1 under bounded DP**, and `workclass`
reaches it under both. This is the tree rule (below) applied per block. Δ₂ is a
max over edges, so the *weakest* block sets it: bounded DP grounds one vertex
per connected component, so a block of two values is a `K₂` plus one ground
edge — a tree — and gives exactly 1. `occupation` and `native.country` each
have a two-value block; `workclass` has a one-value block (`Private`), which is
a bridge to `⊥` under unbounded DP as well. **A partition buys a sensitivity
reduction only as far as its smallest block allows**, which is a design
constraint on the blocks, not a property of the transform.

#### Invariants

| invariant | where | why it matters |
|---|---|---|
| `P_G x_G` returns every cell, max abs error < 1e-10 | `policy.py` self-test | the transform is lossless |
| unbounded `L` equals `L_graph + I`; bounded `L` equals `L_graph + EEᵀ` | `policy.py` dense comparison | bottom edges are represented correctly |
| bottom-edges-only reduces to `Δ₂ = 1`, penalty = `k` | Section 5.1 | the policy path reproduces stock exactly |
| `income` (`K₂` + 2 bottom edges) gives `Δ₂ = 0.8165` | `policy.py` self-test | a non-tree is below 1; only a tree gives exactly 1 |
| nothing in `mechanism/` imports `evaluation/` | `rg -n "import (metrics\|analyze\|figures)" experiment/mechanism/` | the privacy boundary holds |
| joint sums to 32,561; income splits 24,720 / 7,841 | `data.py` self-test | preprocessing is correct |
| mbi flattens a marginal in the order `policy.product_edges` assumes | `pgm.py` self-test | the policy arm indexes `P_G`'s cells by that order; a mismatch would be silent, not fatal |
| the mbi query equals `Graph.transform` | `pgm.py` self-test | the released quantity really is `x_G` |
| mbi's autodiff of it equals `Graph.back` | `pgm.py` self-test | the adjoint the estimator derives is the one the transform requires |

#### Convergence — `iters`, at `rho = 0.16`, seed 0

Mirror descent is run to convergence rather than stopped early, so the
comparison is not confounded by optimisation error. **1,000 iterations per
round**; 3,000 changes nothing.

| iters | arm | age-1way | (0,2,4) | workload | distinct |
|---|---|---|---|---|---|
| 300 | bounded-stock | 0.0324 | 0.3268 | 0.1887 | 10 |
| 300 | **bounded-policy** | 0.0425 | **0.4564** | **0.2977** | **5** |
| 300 | unbounded-stock | 0.0233 | 0.3240 | 0.1853 | 10 |
| 300 | unbounded-policy | 0.0400 | 0.3180 | 0.1900 | 10 |
| **1000** | bounded-stock | 0.0381 | 0.3279 | 0.1895 | 10 |
| **1000** | **bounded-policy** | **0.0331** | **0.3276** | **0.1888** | **10** |
| **1000** | unbounded-stock | 0.0245 | 0.3245 | 0.1856 | 10 |
| **1000** | unbounded-policy | 0.0423 | 0.3192 | 0.1924 | 10 |
| 3000 | bounded-stock | 0.0382 | 0.3280 | 0.1895 | 10 |
| 3000 | bounded-policy | 0.0352 | 0.3289 | 0.1904 | 10 |
| 3000 | unbounded-stock | 0.0246 | 0.3245 | 0.1856 | 10 |
| 3000 | unbounded-policy | 0.0424 | 0.3192 | 0.1927 | 10 |

**`bounded-policy` is the arm that sets the iteration count, and the reason is
structural.** Under unbounded DP every cell carries its own bottom edge, so
`L = L_graph + I` and `λ_min(L) = 1` exactly — the transform is well
conditioned by construction. Under bounded DP there is one ground per connected
*component*, so a connected marginal like `hours.per.week × income` grounds 188
cells through a single edge; `L` is then near-singular, `Z = L⁻¹` is
ill-conditioned, and first-order mirror descent needs far more steps to fit
that measurement.

The failure is not quiet, but at fourteen attributes it is quieter than it was.
With 91 candidates SELECT has plenty of alternatives, so `distinct` falls only
from 10 to 5 rather than collapsing to 1 as it did on five attributes — the
column that caught this last time is now nearly saturated (§9.3). What still
shows it is the error: at 300 iterations `bounded-policy` reads **0.2977** on
the workload against 0.1888 at 1,000, **58% worse**, while the other three arms
move by less than 3%. The arm that needs the iterations is the same one for the
same reason, and it is the only arm whose diagnosis requires looking past
`distinct`.

#### Regression check

`rho = 0.04`, seed 0, `unbounded-stock`:

```
aim.py smoke test        age-1way L1 = 0.0529   (0,2,4) L1 = 0.3302   distinct = 10
metrics.workload_error   0.1961        # mean over all 364 3-way marginals
```

`distinct = 10` is not a sign of health here: with 91 candidates and 10 rounds
SELECT cannot repeat, so every arm reads 10. See §11.

---

Builds on: AIM (McKenna, Mullins, Sheldon, Miklau, VLDB 2022); Blowfish Privacy
(He, Machanavajjhala, Ding, SIGMOD 2014); Design of Policy-Aware Differentially
Private Algorithms (Haney, Machanavajjhala, Ding, 2015); Private-PGM (McKenna,
Sheldon, Miklau, ICML 2019); the Matrix Mechanism (Li, Hay, Rastogi, Miklau,
McGregor, PODS 2010).
