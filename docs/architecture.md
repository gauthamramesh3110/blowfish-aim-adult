# Code architecture

A minimal AIM on the Adult census data, in four arms: a 2x2 over the privacy
definition (bounded / unbounded DP) and what is released (the marginal, or
weights on a Blowfish policy graph). Ten modules, `numpy` for everything
except inference, which is [Private-PGM](https://github.com/ryan112358/mbi).

**The attribute set and the policy are arguments, not globals.** A dataset is a
spec in `mechanism/datasets/`; `data.load` turns it into records plus a
`Schema`, and every mechanism function takes that schema. Adding a dataset means
adding a file, not editing the mechanism.

Two neighbour relations are supported: **unbounded** (a record is added or
removed, as in AIM) and **bounded** (`n` is fixed and public, and a record
moves between values). `aim.run(..., bounded=)` selects between them.

---

## Layout

```
README.md                  the gist and the headline result
dataset/adult.csv          32,561 records, the only input
docs/
  architecture.md          this file
  experiment-results.md    the readings, the figures and the tables
  conclusions.md           what those readings support, and next steps
  kronecker-sum.md         the structured L^-1 the policy transform rests on
  policy-aware-aim-spec.md the specification
  archive/                 the superseded five-attribute experiment, frozen
  figures/                 SVGs, written by figures.py
  papers/                  the source papers
experiment/
  mechanism/               the DP algorithm -- schema.py, data.py, policy.py,
                           pgm.py, aim.py, and datasets/ (one spec per dataset)
  evaluation/              scoring -- metrics.py, analyze.py, figures.py,
                           results.py
  run.py                   the harness, the only thing importing both
  results/                 sweep.json, written by run.py
```

The split is the **privacy boundary**, not just tidiness. `mechanism/` is what
would ship: it reads the real data and spends the budget. `evaluation/` reads
ground truth to score the output, which in a real deployment you could not do
at all — there would be nothing to compare against.

The dependency runs one way only. `evaluation/` imports the domain from
`mechanism/data.py`; nothing in `mechanism/` imports `evaluation/`. That is
checkable, and the mechanism runs with `evaluation/` off the path entirely:

```bash
PYTHONPATH=experiment/mechanism .venv/bin/python -c "
import aim, data, pgm
from datasets import adult
recs, sch = data.load(adult)
true = pgm.dataset(recs, sch)
est, picked = aim.run(true, sch, 0.16, 0, use_policy=True)"
```

Everything runs from the **project root**, with

```
PYTHONPATH=experiment/mechanism:experiment/evaluation
```

`.vscode/settings.json` sets the same two paths for the editor and for new
integrated terminals. Paths inside the code are relative to the project root.

---

## Module map

Arrows mean *imports*.

```mermaid
graph TD
    run["run.py<br/>the sweep, all four arms"]

    subgraph mechanism["mechanism/ -- spends privacy budget"]
        aim["aim.py<br/>SELECT / MEASURE / fit loop"]
        pgm["pgm.py<br/>Private-PGM adapter"]
        policy["policy.py<br/>Blowfish policy graphs"]
        data["data.py<br/>CSV -> integer records"]
        schema["schema.py<br/>Schema, Attribute, graph kinds"]
        datasets["datasets/<br/>one spec per dataset"]
    end

    subgraph evaluation["evaluation/ -- post-processing, sees ground truth"]
        metrics["metrics.py<br/>workload error, range error"]
        analyze["analyze.py<br/>reads JSON only"]
        figures["figures.py<br/>reads JSON only"]
    end

    run --> aim
    run --> metrics
    aim --> pgm
    aim --> policy
    pgm --> schema
    policy --> schema
    data --> schema
    datasets --> data
    run --> datasets
    metrics --> pgm
```

Every arrow crossing the boundary points **into** `mechanism/`, never out.

`schema.py` sits at the bottom with no dependencies at all — not `mbi`, not
`jax`, not even a CSV reader. `data.py` adds the encoders and stops at the
integer encoding. Everything mbi-shaped lives in `pgm.py`: the domain, the
clique naming, the marginal accessor and the estimator. That is why
`evaluation/metrics.py` reaches into `mechanism/` — scoring has to speak the
same coordinates the mechanism produced, and it gets them from `pgm.marginal`,
the same call the mechanism uses.

| side | module | lines | responsibility |
|---|---|---|---|
| mechanism | `schema.py` | 205 | `Schema`, `Attribute`, the three graph kinds. No `mbi`, `jax` or CSV |
| mechanism | `data.py` | 190 | CSV -> integer records + a `Schema`. Encoders only; knows no dataset |
| mechanism | `datasets/` | 2 files | One module per dataset: a CSV path and a column list |
| mechanism | `policy.py` | 516 | Blowfish policy graphs, the structured `L^-1`, sensitivity |
| mechanism | `pgm.py` | 238 | Private-PGM adapter: clique names, the `P_G` query, the fit |
| mechanism | `aim.py` | 200 | The AIM loop: warm start, then SELECT / MEASURE / refit |
| evaluation | `metrics.py` | 97 | Two metrics: 3-way workload error, and range error by interval width |
| evaluation | `analyze.py` | 124 | Turn `sweep.json` into tables, the 2x2 side by side |
| evaluation | `figures.py` | 320 | Turn `sweep.json` into the report's SVGs |
| evaluation | `results.py` | 41 | Read a sweep file and its schema block. JSON only |
| harness | `run.py` | 110 | Sweep over budgets, arms and seeds; writes `sweep.json` |

---

## The data vector, and why it is never built

The theory rests on representing the database as a **histogram over the
domain** — one count per possible record, not one row per actual record:

```
age(73) x hours(94) x education.num(16) x workclass(9) x income(2)
  x fnlwgt(20) x capital.gain(9) x capital.loss(10) x marital.status(7)
  x occupation(15) x relationship(6) x race(5) x sex(2) x native.country(42)
  = 9.413e14 cells
```

That is what makes every counting query a **dot product**, marginals linear,
and the estimation problem convex. It is also a product of the domain, so it
grows multiplicatively in the attribute count: the five attributes this project
started with came to 1,976,256 cells, and all fourteen come to 9.41e14 — 7.5
million GB at 8 bytes a cell.

**Nothing in this codebase ever forms it.** Every quantity anyone asks for is a
*marginal*, and both sides can produce one without the joint:

| who | asks for | gets it from |
|---|---|---|
| `aim.measure` | `M_r(D)`, a true marginal | `Dataset.project` — counts records into `r`'s cells, O(n + cells) |
| `aim.select` | `M_r(model)` | variable elimination over the junction tree |
| `metrics` | 3-way and 1-way marginals of both | the same two calls |

`pgm.marginal(p, S, sch)` is the single accessor, and `p` is either the true
`mbi.Dataset` or the fitted model — mbi gives both the same `project`
interface. So `select`'s two terms are literally the same call against
different arguments, and `aim.run` returns the **model**, not a joint.

The consequence is that the attribute count is not a memory question — not for
inference, not for scoring, and (since the Laplacian is structured too) not for
the policy transform. What is left is the edge list; see the ceilings at the
end of this file.

---

## One AIM run

```mermaid
flowchart TD
    A["zero potentials<br/>= the uniform joint"] --> B["warm start:<br/>14 one-way marginals<br/>(+ record count n if unbounded)<br/>10% of budget"]
    B --> C["pgm.fit, 1,000 iterations"]
    C --> D{"rounds left?"}
    D -->|yes| E["SELECT<br/>exponential mechanism over<br/>91 candidate 2-way marginals"]
    E --> F["MEASURE<br/>Gaussian noise"]
    F --> G["pgm.fit, 1,000 iterations<br/>warm-started from the<br/>previous potentials"]
    G --> D
    D -->|no| H["final pgm.fit<br/>5,000 iterations"]
    H --> I["fitted model<br/>(never a joint)"]
```

### Budget

Tracked in zCDP throughout, because it composes by addition.

| step | share | mechanism | cost |
|---|---|---|---|
| warm start | 10%, split **15** ways unbounded / **14** bounded | Gaussian, `sigma_warm` | `rho = 1/(2 sigma^2)` each |
| SELECT, per round | 45% / rounds | exponential, `eps` | `rho = eps^2/8` |
| MEASURE, per round | 45% / rounds | Gaussian, `sigma_meas` | `rho = 1/(2 sigma^2)` |

The warm start covers the 14 one-way marginals, **and the record count `n` under
unbounded DP** — there `n` is exactly what differs between neighbours, so it is
not public and has to be measured (sensitivity 1, since no other edge changes
the total), and `pgm.fit` receives the noisy `n_hat` rather than `true.sum()`.
Under bounded DP `n` is public, the warm start splits 14 ways instead of 15, and
the true total is used.

Only these three touch the data. `pgm.fit` and everything downstream are
post-processing, so they are free. All four arms spend exactly the same `rho`;
what differs is the neighbour relation and what is released.

### MEASURE

```python
return x + rng.normal(0, sigma * sensitivity(bounded), size=x.shape)
```

`aim.sensitivity` is the L2 sensitivity of a raw marginal, and it depends on the
neighbour relation: **1** unbounded, since adding or removing one record moves
`x` by `e_u`; **sqrt(2)** bounded, since `n` is fixed so a record moves and `x`
changes by `e_u - e_v`.

The key property is that **the whole marginal costs the same as a single cell**
— every record contributes a count of one to exactly one cell, so the noise
level does not depend on how many cells the marginal has. That is why AIM
measures entire marginals rather than individual queries.

### SELECT

AIM's quality score, equation (1) of the paper, with all workload weights 1:

```
q_r = ||M_r(D) - M_r(model)||_1  -  sqrt(2/pi) * sigma * Delta * penalty
```

The first term is how badly the current model explains marginal `r`. The second
is what measuring it would cost anyway, so large marginals are discounted where
noise would swamp the gain.

`aim.cost` supplies `(Delta, penalty)` for whichever arm is running —
`(sensitivity(bounded), cell count)` for stock, `(G.delta, G.penalty)` under a
policy. Stock is
the special case where the only edges are the bottom ones, so one formula
serves both.

The score's own sensitivity differs by arm, and `aim.score_sensitivity` returns
it: **1 for stock**, because add/remove moves one cell by one, so one L1 term
moves by one; **2 under a policy**, because a policy also admits substitution
along a graph edge, which moves two cells.

**The workload does not appear here.** AIM's score is `w_r × (…)`, weighting a
candidate by its workload relevance; every `w_r` is 1 in this implementation and
`CANDIDATES` is all 91 2-way marginals. `metrics.THREE_WAY` — the
workload — lives in `evaluation/` and is never imported by `mechanism/`. So
SELECT measures whatever the model currently explains worst, with no channel by
which the queries you care about could influence it. See spec §11.

---

## How marginals of different shapes are fitted together

This is what `pgm.py` hands to Private-PGM, and the one idea worth
internalising.

There is only ever **one unknown**: the distribution. Each measurement is a
linear function of one of its marginals, `y_r = Q_r M_r(x)`, so a set of
measurements is one over-determined system, and the fit minimises

```
sum_r  || (Q_r M_r(x) - y_r) / scale_r ||^2
```

Marginals that share an attribute meet on the same cells and negotiate; that
shared attribute is the only coupling between them.

Private-PGM never carries `x` itself. It represents the distribution by
**potentials on the measured cliques** — `p(x) ∝ exp(sum_c theta_c(x_c))` — and
optimises over the marginal polytope by mirror descent, using a junction tree
to move between potentials and marginals. So the working representation grows
with what has been *measured*, not with the domain.

```mermaid
flowchart LR
    T["potentials<br/>one per measured clique"] --> M["marginals<br/>via the junction tree"]
    M --> P1["Q(mu) for (0,1)"]
    M --> P2["Q(mu) for (1,4)"]
    P1 --> R1["residual<br/>minus y"]
    P2 --> R2["residual<br/>minus y"]
    R1 --> G["grad, by autodiff"]
    R2 --> G
    G --> U["mirror descent step"]
    U --> T
```

Two things follow, and they are why the old dense fit could stand in for this
one at all:

- Counts stay positive for free — the model is an exponential family, so no
  clipping is needed.
- `log(model)` stays in the span of the measured marginals. The **log-linear**
  family is the model class either way; what differs is that the junction tree
  is now built explicitly rather than implied by the update.

Anything not pinned down by a measured marginal comes out at its
**maximum-entropy** value. Measure `age x workclass` and `workclass x income`
and the fit returns age and income conditionally independent given workclass.
That is the model class, not a bug — and it is why SELECT matters.

Under a policy, `Q_r` is `P_G^-1` rather than the identity, so the residual is
taken in **edge space**, where the noise actually is and where it stays
isotropic. Private-PGM's autodiff supplies the adjoint `(P_G^-1)^T` that maps
it back — the step `policy.Graph.back` writes out by hand, and `pgm.py`'s
self-test checks the two agree. A missing `graphs[S]` leaves `Q_r` as the
identity, so both kinds of measurement mix in one fit.

---

## The policy arm

Full detail is in `policy-aware-aim-spec.md`. What the code does:

A **Blowfish policy** is one graph per attribute. An edge `(u,v)` promises that
values `u` and `v` stay indistinguishable — and *only* the pairs you draw are
promised, unlike standard DP, which promises every pair. Fewer promises, less
noise. Attributes combine by the graph Cartesian product: two cells are
adjacent iff they differ on exactly one axis and that axis's two values are
joined.

| attribute | policy | graph |
|---|---|---|
| age | threshold, θ=7 | within 7 years |
| hours.per.week | threshold, θ=8 | within 8 hours |
| education.num | threshold, θ=2 | within 2 levels |
| workclass | partition, 4 blocks | complete inside a block, nothing across |
| income | full protection | complete graph `K_2` |

Bottom edges are added universally on top of these, so a full-protection axis
carries both `K_k` and its bottom edges.

### The transform

Design paper, Theorem 4.1: `W x = W_G x_G`, where `x_G = P_G^-1 x` and
`W_G = W P_G`. Run a *stock* Gaussian mechanism on `(W_G, x_G)` and you get the
Blowfish guarantee on `(W, x)`. That is why the policy lands in MEASURE and
nowhere else structurally.

`P_G` is the signed vertex-edge incidence matrix — one row per cell, one column
per edge, `+1`/`-1` at the endpoints — and its right inverse is
`P_G^-1 = P_G^T (P_G P_G^T)^-1` (Design paper, Lemma 4.8).

### How it is computed

`P_G` is **never built**. For `age x hours` it would be 6,862 x 104,532, or
5.74 GB, of which over 99.9% is zeros — every column holds at most two
non-zeros. Instead `Graph` keeps two arrays, `U` and `V`, holding each edge's
endpoints — 1.7 MB, the same information. Both matrix products become index
operations:

| operation | implemented as | cost |
|---|---|---|
| `P_G^T z` | `z[U] - z[V]` (gather) | O(edges) |
| `P_G r` | `bincount(U,r) - bincount(V,r)` (scatter) | O(edges) |

`L = P_G P_G^T`, the grounded Laplacian, is **not built either** — nor its
inverse `Z`, which would be cells x cells. The Cartesian product's Laplacian is
a Kronecker sum of the per-attribute ones, so it diagonalises in the product of
their eigenbases, and the bottom edges are all that is added on top: `+I` under
unbounded, a rank-`c` term under bounded (spec §5.2). `Kron` holds `Z` as
`diag(d) + G H^T` in that basis — `O(k*c + sum_a k_a^2)` rather than `k^2` —
and applying it is a contraction against the per-axis eigenvectors. The
transform is then two steps:

Full treatment — what a Kronecker sum is, why the product graph has one, and
what it costs against a dense inverse — in
[`kronecker-sum.md`](kronecker-sum.md).

```
z    = Z @ x        levels
x_G  = z[U] - z[V]  differences along each edge
```

For a **pure** line graph this is exactly the cumulative histogram (Design
paper, Example 4.1) — verified on `education.num`, where a path graph with one
end grounded reproduces the suffix sums.

How close the deployed graphs come to that depends on the bottom edges. Under
**bounded** there is one ground per component, nothing inside a range touches
it, and levels accumulate much as the textbook case predicts — a range query's
edge count saturates rather than tracking the width. Under **unbounded** every
cell has its own link to ground, so levels stay local and the edge count grows
with width. Spec §9.1 has the counts.

### Bottom, and why nothing is grounded

The graph carries an extra vertex, **bottom**, meaning "this record is
absent". Every cell is joined to it, and the Design paper's Case I
says a bottom-edge contributes a column with a **single `+1`** rather than a
`+1/-1` pair. Bottom is simply vertex `k`, pinned at level zero.

That makes `L = P_G P_G^T = L_graph + I`, which is positive definite, so the
matrix is invertible as it stands. There is no rank deficiency, nothing to
ground, and no per-component bookkeeping. `P_G x_G` returns **every** cell.

The same formula still computes the sensitivity, because bottom reads as zero:
a bottom-edge column gives simply `Z[u,u]`.

### Sensitivity

`Delta_2` is the max column L2 norm of `P_G^-1 P_G`. Expanding that column
collapses it to the **effective resistance** of the edge, so it is three array
lookups in `Z` rather than a matrix product. The effective-resistance framing is
ours rather than the papers'; `policy.py` verifies it against the direct matrix
computation.

| marginal | cells | bounded edges | bounded `Delta_2` | unbounded edges | unbounded `Delta_2` |
|---|---|---|---|---|---|
| age | 73 | 484 | 0.4872 | 556 | 0.4604 |
| hours.per.week | 94 | 717 | 0.4604 | 810 | 0.4376 |
| education.num | 16 | 30 | 0.7862 | 45 | 0.6802 |
| workclass | 9 | 11 | 1.0000 | 16 | 1.0000 |
| income | 2 | 2 | 1.0000 | 3 | 0.8165 |
| age x hours | 6,862 | 97,671 | 0.3557 | 104,532 | 0.3444 |

Edge counts include the bottom edges: `k` of them under unbounded (one per
cell), one per connected component under bounded — so `workclass`, whose four
blocks are four components, carries 4 rather than 9.

`Delta_2` calibrates noise per released number. It falls under a policy while
the number of released values rises — age publishes 556 numbers instead of 73 —
so both factors enter the error of any reconstruction.

## Key invariants

| invariant | where | why it matters |
|---|---|---|
| joint sums to 32,561; income splits 24,720 / 7,841 | `data.py` self-test | preprocessing is correct |
| nothing in `mechanism/` imports `evaluation/` | `grep -rn -e metrics -e analyze experiment/mechanism/` | the privacy boundary holds |
| stock arm gives age-1way 0.0323 and `(0,2,4)` 0.2904 at `rho=0.04`, seed 0 | `aim.py` smoke test | the mechanism has not drifted |
| `L` equals `L_graph + I` | `policy.py` algebra check | bottom contributes exactly the identity |
| `P_G x_G` returns every cell exactly | `policy.py` self-test | the transform is lossless and nothing is grounded |
| every metric falls as `rho` rises | `analyze.py` output | budget is actually buying utility |

---

## Running it manually

All commands from the **project root**, with

```bash
export PYTHONPATH=experiment/mechanism:experiment/evaluation
```

### 1. Environment

Needs `numpy` and `mbi` (Private-PGM), the latter pulling `jax`, `optax`,
`networkx` and `scipy`. Python 3.14 here; no `pip` on the system interpreter,
so bootstrap a venv:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt
```

`jaxlib` publishes cp314 wheels, so 3.14 needs no special handling. `pgm.py`
sets `jax_enable_x64` on import — mbi stalls in float32 at these counts.

### 2. Data self-test — seconds

```bash
.venv/bin/python experiment/mechanism/data.py
```

Expect `total 32561.0` and the income split above.

### 3. Policy self-test — about 20 seconds

```bash
.venv/bin/python experiment/mechanism/policy.py
```

Prints the sensitivity table, the 2-way candidates, a round-trip check, and two
things that guard the structured `L^-1`: `Kron` against a materialised dense
inverse for every marginal and both relations (agreeing to ~1e-13), and three
marginals up to five attributes at once, which no dense inverse could have
held. Building the graphs is now the fast part; the dense references in the
test are what takes the time.

### 4. Inference self-test — under a minute

```bash
.venv/bin/python experiment/mechanism/pgm.py
```

Checks the three things the adapter has to get right: that mbi flattens a
marginal in the same order `policy.product_edges` assumes,
that the query really is `P_G^-1`, and that mbi's autodiff of it reproduces
`Graph.back`. All errors should be at machine precision.

### 5. End-to-end smoke test — about a minute

```bash
.venv/bin/python experiment/mechanism/aim.py
```

Two budgets x two arms, seed 0. Expect:

```
rho=0.01    policy=False   21.8s  age-1way L1=0.0616  3way L1=0.3105  distinct=5
rho=0.01    policy=True    21.3s  age-1way L1=0.1065  3way L1=0.3469  distinct=4
rho=0.04    policy=False    8.9s  age-1way L1=0.0309  3way L1=0.2892  distinct=5
rho=0.04    policy=True    17.7s  age-1way L1=0.0559  3way L1=0.3020  distinct=5
```

These are the regression check — the errors must reproduce exactly; the times
will not, since JIT compilation is amortised across the process.

Note that this smoke test runs `bounded=False` only, so it does **not** cover
the arm that sets `iters` (spec §12). A change to the estimator or the step
rule has to be checked against `bounded=True, use_policy=True` as well.

### 5. The sweep — about an hour

```bash
.venv/bin/python experiment/run.py
```

5 budgets x 4 arms x 5 seeds = 100 runs. Writes `experiment/results/sweep.json`
after each budget block, so partial results survive an interrupt. Redirect
stdout if you background it:

```bash
nohup .venv/bin/python experiment/run.py \
  > experiment/results/sweep.log 2>&1 &
```

### 6. The tables and figures

```bash
.venv/bin/python experiment/evaluation/analyze.py
.venv/bin/python experiment/evaluation/figures.py     # -> docs/figures/*.svg
```

Both read `sweep.json` only, so either can be rerun without the mechanism on
the path.

### Changing the experiment

| to change | edit |
|---|---|
| budgets, seeds, arms | `run.py` top constants |
| rounds, fit iterations | `aim.run(rounds=, iters=)` |
| the estimator, or its step rule | `pgm.fit` — swap `estimation.mirror_descent` |
| budget split across steps | `aim.run`, the `rho_warm` / `rho_round` block |
| candidate set or workload | `aim.CANDIDATES`, `metrics.THREE_WAY` |
| the policy itself | `policy.POLICY` — one line per attribute |
| the neighbour relation | `aim.sensitivity`, `aim.score_sensitivity`, and the bottom-edge block in `policy.Graph.__init__` |
| which attributes are in play | `mechanism/data.py` — `ATTRS`, `SIZES`, the loader, and `policy.POLICY` |
| a metric | `evaluation/metrics.py`, then add it to `run.evaluate` |

**Nothing left scales with the domain.** Inference grows with the measured
cliques; `data.load` and the scoring work marginal by marginal; and the policy
transform holds `L^-1` in the Kronecker eigenbasis rather than densely. All
fourteen attributes are what the experiment now runs — the joint would be
**9.41e14 cells** and is not formed at any point, in either arm.

The 105 policy graphs the sweep needs (14 one-way + 91 two-way, in both
neighbour relations) build in **3.5 s and 60 MB**, and their edge lists come to
419,243 edges unbounded / 379,777 bounded. The transform also reaches marginals
a dense inverse could never have held:

| marginal | cells | edges | build | dense `Z` would have been |
|---|---|---|---|---|
| `age x hours` | 6,862 | 104,532 | 0.0s | 359 MB |
| `age x hours x education.num` | 109,792 | 1,871,510 | 0.1s | 90 GB |
| the original five attributes | 1,976,256 | 36,212,396 | 2.8s | 29,099 GB |

**What scales now is the edge list**, `O(E)` rather than `O(cells²)` — and it
is not an implementation detail, since the released quantity is literally one
number per edge.

### What the attribute count actually costs

Not memory. **Compilation**, and the round budget.

`pgm` is compile-bound at this width: the model is a few hundred KB of
potentials, but SELECT projects 91 candidates a round and the scoring projects
364, and the clique set changes every round, so each of those is an XLA program
never seen before or again. Measured cold, one run was **703 s of which roughly
500 s was compilation** — and the scoring another 1,055 s. Two settings in
`pgm.py` fix it without touching a number: a persistent on-disk compilation
cache (shapes recur even when whole programs do not) and running projections
eagerly, so the work decomposes into primitives the cache can hit rather than
fusing into one unreusable program. The fit keeps `jit`, because it runs one
program a thousand times. Together: **1,758 s → 99 s** for a run and its
scoring. The sweep is ~3.5 h.

The round budget is the real constraint, and it is not one this code can
optimise away. There are 91 candidate 2-way marginals and 10 rounds, so SELECT
can measure at most 11% of them, and `rho` is divided among the rounds rather
than annealed — raising `rounds` splits the same budget more ways. That is a
property of the experiment to read off the `distinct` column, not a bug.

One caveat if you do raise `rounds`. Private-PGM's memory is the junction tree
over the measured cliques, and a dense enough set of them triangulates into
something much larger than its parts: at 10 measured 2-way cliques the tree is
0.5 MB and its widest clique holds 61,320 cells, but at 20 the median is 2.2 MB
with a 4.4M-cell clique, and at 28 the median is 26 MB. Real AIM guards this
with a `max_model_size` filter over candidates, which this implementation does
not have.
