# AGENTS.md

This file provides guidance to Codex (Codex.ai/code) when working with code in this repository.

A research implementation of **AIM under a Blowfish privacy policy**, measured
against standard-DP AIM on the Adult census and BRFSS diabetes datasets. The
question is what a policy-aware release buys and what it costs at matched
privacy budget.

## Commands

**`PYTHONPATH` is mandatory.** `experiment/mechanism/` and
`experiment/evaluation/` are flat directories, not packages — modules import
each other by bare name (`import aim`). Nothing runs without this:

```bash
export PYTHONPATH=experiment/mechanism:experiment/evaluation:experiment/studies
```

Everything runs from the **project root**; paths inside the code are relative
to it. `.vscode/settings.json` sets the same three paths for the editor.

```bash
.venv/bin/python experiment/studies/policy_comparison/run.py  # sweep: 100 runs, ~2.8 h
.venv/bin/python experiment/studies/policy_comparison/run.py --quick  # 4-run check
.venv/bin/python experiment/studies/policy_comparison/run.py --dataset diabetes --quick
.venv/bin/python experiment/studies/policy_comparison/run.py --dataset diabetes  # 100 runs
.venv/bin/python experiment/studies/policy_comparison/analyze.py  # headline summary
.venv/bin/python experiment/studies/policy_comparison/analyze.py --full
.venv/bin/python experiment/studies/policy_comparison/figures.py
.venv/bin/python experiment/studies/policy_comparison/figures.py experiment/results/policy_comparison/diabetes/sweep.json --out-dir experiment/studies/policy_comparison/diabetes/figures
.venv/bin/python experiment/studies/theta_sweep/run.py --quick  # Adult-age theta smoke test
.venv/bin/python experiment/studies/theta_sweep/analyze.py experiment/results/theta_sweep/adult/age/quick.json
.venv/bin/python experiment/studies/theta_sweep/figures.py  # -> theta_sweep/adult/age/figures/*.svg
```

`analyze.py` and `figures.py` take an optional sweep path, so another saved run
can be re-read without moving files.

**There is no test framework.** Each module's `__main__` is its self-test, and
they are the regression suite — run the one for whatever you touched:

```bash
.venv/bin/python experiment/mechanism/schema.py   # threshold/full edges, hashing
.venv/bin/python experiment/mechanism/data.py     # public domain sizes and bounds
.venv/bin/python experiment/mechanism/policy.py   # Delta_2, solver vs dense inv(L), cache isolation
.venv/bin/python experiment/mechanism/pgm.py      # axis alignment, the P_G query, its adjoint
.venv/bin/python experiment/mechanism/aim.py      # end-to-end smoke test, 4 configs
```

Expected values for all of these are in **`experiment/studies/policy_comparison/adult/POLICY.md`**,
under "Reference values". The `Δ₂`/penalty table there is data-independent —
it must reproduce *exactly*, and any drift is a bug, not noise.

## The privacy boundary

The `mechanism/` / `evaluation/` split is a hard invariant, not tidiness.
`mechanism/` is what would ship: it reads real data and spends budget.
`evaluation/` reads ground truth to score the output, which no real deployment
could do. **Nothing in `mechanism/` may import `evaluation/`**, and the
dependency runs one way only (`evaluation/metrics.py` imports *from*
`mechanism/`). Check it:

```bash
grep -rn -e "import metrics" -e "import analyze" -e "import figures" experiment/mechanism/
```

Only orchestration runners under `experiment/studies/` import both sides.
Study analyzers read saved JSON only.

## Architecture

Mechanism modules, in dependency order:

| module | role |
|---|---|
| `schema.py` | `Schema`, `Attribute`, threshold and full policies. No `mbi`, `jax` or CSV. |
| `data.py` | `ordered`/`categorical` declarations plus CSV encoding; knows no dataset. |
| `studies/policy_comparison/<dataset>/dataset.py` | one dataset's CSV path, encoding choices, and policies |
| `_dense_solver.py` | builds and inverts `L = P_G P_Gᵀ` for `policy.py` |
| `policy.py` | Blowfish policy graphs: `P_G`, transforms, sensitivity |
| `pgm.py` | Private-PGM (`mbi`) adapter: clique naming, the `P_G` query, the fit |
| `aim.py` | the SELECT / MEASURE / refit loop |

Four things about the design are load-bearing and not obvious from any single
file:

**The schema is an argument, not a global.** Everything that needs the attribute
set takes one: `policy.graph(S, sch, bounded)`, `pgm.marginal(p, S, sch)`,
`aim.run(true, sch, rho, seed, ...)`. Adding a dataset is adding a dataset
folder under `studies/policy_comparison/`; no mechanism code changes. Both
caches key on `(schema, …)`, and they must — keyed by `(S, bounded)` alone, a
second schema would silently be handed the first one's graph.

**Nothing ever forms the joint.** The 14-attribute domain is 7.32e13 cells. The
data stays as records and the model is a graphical model over measured cliques.
The dense policy solver is limited to the one- and two-way marginals AIM
measures, at most 1,260 cells here; it rejects more than 7,000 cells rather than
risk an accidental allocation of a higher-dimensional transform.

**`pgm.marginal(p, S, sch)` is the single accessor**, and `p` is *either* the true
`mbi.Dataset` or a fitted model — `mbi` gives both the same `project` interface.
That is why `aim.select`'s two terms are the same call with different arguments,
and why `aim.run` returns the model rather than a joint.

**The Blowfish transform enters through one hook.** `mbi`'s `LinearMeasurement`
carries a `query` field and minimises `‖query(μ) − y‖²/σ²`. `pgm.Transform` *is*
`P_G⁻¹`, so the residual is taken in edge space where the noise is isotropic, and
`mbi`'s autodiff supplies the adjoint that `policy.Graph.back` used to compute by
hand. This is the entire integration point — there is no fork of upstream `mbi`.

### Coordinate conventions

The codebase names marginals by **axis-index tuple** — `(0, 3)` — because
`policy` and the scoring index into the schema. `mbi` names them by
**attribute** — `("age", "workclass")`. `pgm.clique` converts, and **order
matters**: `mbi`'s `project` is order-sensitive and `policy.product_edges` lays
cells out in C order over `S`. A mismatch would be silently wrong rather than
fatal, which is why `pgm.py`'s self-test checks it directly.

**Ordered domains are public and fixed-width.** Their lower bound, exclusive
upper bound, width, and threshold are declared in each dataset file. Empty bins
remain vertices so missing observations cannot change policy distance. Every
categorical attribute has a declared value order and a full graph.

## Things that will bite you

**Never run another JAX process against `.jaxcache/` while a sweep is running.**
It cost an 11× slowdown on one run before the cause was found. Use
`BLOWFISH_JAX_CACHE` to point a side job elsewhere.

**Do not "optimise" `pgm.marginal` by removing `jax.disable_jit()`.** The read
side is deliberately eager and the fit is deliberately jitted; the reasoning is
at the top of `pgm.py`. Reversing it costs ~18× on a sweep.

**Keep `iters=1000` until convergence is recalibrated.** The previous policy
needed all 1,000 mirror-descent steps in its bounded-policy arm. That evidence
is stale for the fixed-width/full-categorical policy, but lowering the setting
without a new convergence study would be unsafe.

**`Δ₂` is a privacy parameter and must be exact.** `DenseGraphSolver` reads the
needed diagonal and edge-resistance entries directly from `L⁻¹`. Do not
substitute an approximation.

**Budget accounting is zCDP throughout**: Gaussian costs `rho = 1/(2σ²)`,
exponential costs `rho = ε²/8`. Under unbounded DP `n` is *not* public — it is
exactly what differs between neighbours — so it is measured and costs budget.

## Docs

Read these before changing behaviour; they are current and detailed.

| file | what it holds |
|---|---|
| `experiment/studies/policy_comparison/README.md` | the `P_G` transform, algorithm, sensitivity, protocol, metrics, disclosure, limitations — common across datasets |
| `experiment/studies/policy_comparison/adult/POLICY.md` | Adult's data, per-attribute policy, disclosure numbers, and regression reference values |
| `experiment/studies/policy_comparison/diabetes/POLICY.md` | Diabetes's data and per-attribute policy |
| `experiment/studies/theta_sweep/README.md` | generic threshold-radius runner and result format |
| `docs/ARCHITECTURE.md` | module layout, the privacy boundary, mechanics of the transform |
| `experiment/studies/policy_comparison/adult/RESULT.md` | Adult 2 × 2 readings, figures, and tables |
| `experiment/studies/policy_comparison/diabetes/RESULT.md` | Diabetes 2 × 2 readings, figures, and tables |
| `experiment/studies/theta_sweep/adult/age/RESULT.md` | focused age-threshold readings and figure links |
| `docs/CONCLUSIONS.md` | what the readings support, and next steps |
| `docs/papers/` | the six source papers |

**Study results are load-bearing documentation.** Changing the mechanism
invalidates every number in the relevant `RESULT.md` and `POLICY.md` reference
values. Either re-run the sweep and update them, or say explicitly which
numbers are now stale — do not leave them silently wrong.
