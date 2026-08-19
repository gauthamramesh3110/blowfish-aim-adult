# AGENT.md

This file provides guidance to Codex and other coding agents working in this
repository.

A research implementation of **AIM under a Blowfish privacy policy**, measured
against stock AIM on the Adult census dataset. The question is what a
policy-aware release buys and what it costs at matched privacy budget.

## Audience and scope

This is a master's-level learning project. Prefer plain language, short code
paths, and explanations the author can reproduce in a meeting. The core story
is the 2 × 2 comparison: bounded versus unbounded neighbours, and standard AIM
versus Blowfish-aware AIM. Advanced linear algebra belongs in technical
reference material, not in the main explanation.

Preserve mathematical and privacy correctness even when simplifying. Hide
unnecessary implementation detail rather than replacing exact sensitivity or
budget calculations with approximations.

The current experiment evaluates a fitted Private-PGM model; it does not export
a sampled synthetic CSV. Keep that limitation explicit when describing the
project.

## Commands

**`PYTHONPATH` is mandatory.** `experiment/mechanism/` and
`experiment/evaluation/` are flat directories, not packages — modules import
each other by bare name (`import aim`). Nothing runs without this:

```bash
export PYTHONPATH=experiment/mechanism:experiment/evaluation
```

Everything runs from the **project root**; paths inside the code are relative
to it. `.vscode/settings.json` sets the same two paths for the editor.

```bash
.venv/bin/python experiment/run.py                    # the sweep: 100 runs, ~2.8 h
.venv/bin/python experiment/run.py --quick            # 4-run check -> quick.json
.venv/bin/python experiment/run.py --dataset adult5   # a different schema
.venv/bin/python experiment/evaluation/analyze.py     # sweep.json -> headline summary
.venv/bin/python experiment/evaluation/analyze.py --full  # complete tables
.venv/bin/python experiment/evaluation/figures.py     # sweep.json -> docs/figures/*.svg
```

`analyze.py` and `figures.py` take an optional sweep path, so an archived run
can be re-read without moving files.

**There is no test framework.** Each module's `__main__` is its self-test, and
they are the regression suite — run the one for whatever you touched:

```bash
.venv/bin/python experiment/mechanism/schema.py   # partition blocks, edge lists, hashing
.venv/bin/python experiment/mechanism/data.py     # domain sizes, every value observed
.venv/bin/python experiment/mechanism/policy.py   # Delta_2, Kron vs dense inv(L), cache isolation
.venv/bin/python experiment/mechanism/pgm.py      # axis alignment, the P_G query, its adjoint
.venv/bin/python experiment/mechanism/aim.py      # end-to-end smoke test, 4 configs
```

Expected values for all of these are in **`docs/policy-aware-aim-spec.md` §12**.
The `Δ₂`/penalty table there is data-independent — it must reproduce *exactly*,
and any drift is a bug, not noise.

## The privacy boundary

The `mechanism/` / `evaluation/` split is a hard invariant, not tidiness.
`mechanism/` is what would ship: it reads real data and spends budget.
`evaluation/` reads ground truth to score the output, which no real deployment
could do. **Nothing in `mechanism/` may import `evaluation/`**, and the
dependency runs one way only (`evaluation/metrics.py` imports *from*
`mechanism/`). Check it:

```bash
rg -n "import (metrics|analyze|figures)" experiment/mechanism/
```

`run.py` is the only module that imports both sides.

## Architecture

Mechanism modules, in dependency order:

| module | role |
|---|---|
| `schema.py` | `Schema`, `Attribute`, the three graph kinds. No `mbi`, `jax` or CSV. |
| `data.py` | CSV → integer records + a `Schema`. Encoders only; knows no dataset. |
| `datasets/` | one module per dataset: a CSV path and a column list, nothing else |
| `_kron.py` | internal structured `L⁻¹` implementation used by `policy.py` |
| `policy.py` | Blowfish policy graphs: `P_G`, transforms, sensitivity |
| `pgm.py` | Private-PGM (`mbi`) adapter: clique naming, the `P_G` query, the fit |
| `aim.py` | the SELECT / MEASURE / refit loop |

Four things about the design are load-bearing and not obvious from any single
file:

**The schema is an argument, not a global.** Everything that needs the attribute
set takes one: `policy.graph(S, sch, bounded)`, `pgm.marginal(p, S, sch)`,
`aim.run(true, sch, rho, seed, ...)`. Adding a dataset is adding a file to
`datasets/`; no mechanism code changes. Both caches key on `(schema, …)`, and
they must — keyed by `(S, bounded)` alone, a second schema would silently be
handed the first one's graph.

**Nothing ever forms the joint.** The 14-attribute domain is 9.41e14 cells. The
data stays as records, the model is a graphical model over measured cliques, and
`_kron.Kron` holds `L⁻¹` in the Kronecker eigenbasis rather than densely. Every
quantity anyone asks for is a marginal. Adding an attribute is a scope decision,
never a memory one — do not reintroduce anything that materialises the domain
product.

**`pgm.marginal(p, S, sch)` is the single accessor**, and `p` is *either* the
true `mbi.Dataset` or a fitted model — `mbi` gives both the same `project`
interface. That is why `aim.select`'s two terms are the same call with different
arguments, and why `aim.run` returns the model rather than a joint.

**The Blowfish transform enters through one hook.** `mbi`'s
`LinearMeasurement` carries a `query` field and minimises
`‖query(μ) − y‖²/σ²`. `pgm.Transform` *is* `P_G⁻¹`, so the residual is taken in
edge space where the noise is isotropic, and `mbi`'s autodiff supplies the
adjoint that `policy.Graph.back` used to compute by hand. This is the entire
integration point — there is no fork of upstream `mbi`.

### Coordinate conventions

The codebase names marginals by **axis-index tuple** — `(0, 3)` — because
`policy` and the scoring index into the schema. `mbi` names them by
**attribute** — `("age", "workclass")`. `pgm.clique` converts, and **order
matters**: `mbi`'s `project` is order-sensitive and `policy.product_edges` lays
cells out in C order over `S`. A mismatch would be silently wrong rather than
fatal, which is why `pgm.py`'s self-test checks it directly.

**Domain sizes are discovered, not declared.** Quantile ties can merge bins, so
an encoder returns the size it achieved and `data.load` builds the `Schema` from
that. `load` then asserts every domain value is observed — an unused value would
be an isolated vertex in the policy graph.

**A partition is declared as named groups, never as index ranges.**
`Partition.blocks()` derives the `(lo, hi)` pairs from the group lengths and the
loader derives the value ordering from the same groups, so the two cannot
disagree. They used to be separate literals in `data.py` and `policy.py`;
reordering one would have moved `Δ₂` with nothing to catch it.

## Things that will bite you

**Never run another JAX process against `.jaxcache/` while a sweep is running.**
It cost an 11× slowdown on one run before the cause was found. Use
`BLOWFISH_JAX_CACHE` to point a side job elsewhere.

**Do not "optimise" `pgm.marginal` by removing `jax.disable_jit()`.** The read
side is deliberately eager and the fit is deliberately jitted; the reasoning is
at the top of `pgm.py`. Reversing it costs ~18× on a sweep.

**`iters=1000` is calibrated, not arbitrary.** Under bounded DP there is one
ground per connected component, so `L` is near-singular and mirror descent needs
the steps. At 300 the `bounded-policy` arm is 58% worse on the workload while
the other three move by <3% (spec §12). Lowering it silently breaks one arm only.

**`Δ₂` is a privacy parameter and must be exact.** That is why `_kron.Kron`
computes effective resistances in closed form rather than using a sparse
factorisation or a randomised sketch. Do not substitute an approximation.

**Budget accounting is zCDP throughout**: Gaussian costs `rho = 1/(2σ²)`,
exponential costs `rho = ε²/8`. Under unbounded DP `n` is *not* public — it is
exactly what differs between neighbours — so it is measured and costs budget.

## Docs

Read these before changing behaviour; they are current and detailed.

| file | what it holds |
|---|---|
| `docs/policy-aware-aim-spec.md` | data, policy, the `P_G` transform, sensitivity, protocol, metrics, disclosure, limitations, reference values |
| `docs/architecture.md` | module layout, the privacy boundary, mechanics of the transform |
| `docs/experiment-results.md` | readings, figures, tables — the measurements only |
| `docs/conclusions.md` | what the readings support, and next steps |
| `docs/kronecker-sum.md` | the Kronecker sum: what it is, why `_kron.Kron` uses one |
| `docs/archive/` | superseded runs, frozen — never edited |
| `docs/papers/` | the six source papers |

Superseded sweeps live in `experiment/results/archive/sweep-<what>.json`; the
convention is to archive before re-running, never to overwrite in place.

**Results are load-bearing documentation.** Changing the mechanism invalidates
every number in `experiment-results.md` and spec §12. Either re-run the sweep
and update them, or say explicitly which numbers are now stale — do not leave
them silently wrong.
