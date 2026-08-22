# Architecture

This document is a short guide to the code. Read the
[policy-comparison method](../experiment/studies/policy_comparison/README.md)
for the experiment and privacy semantics.

## Data flow

```text
studies/policy_comparison/run.py
 ├─ <dataset>/encoding.py → data.py      encode records and domain
 ├─ <dataset>/policy_spec.py → policy.py form policy graphs from thresholds
 ├─ aim.py                      run one mechanism arm
 │  ├─ policy.py               build the Blowfish transform
 │  │  └─ _dense_solver.py     solve the policy Laplacian
 │  └─ pgm.py                  fit a Private-PGM model
 └─ metrics.py                 compare the model with real data
       ↓
experiment/studies/policy_comparison/<dataset>/results/sweep.json
       ↓
analyze.py and figures.py
```

For a first pass, read `run.py`, `aim.py`, one dataset's `encoding.py` and
`policy_spec.py`, and `metrics.py`. Read `policy.py`, `_dense_solver.py`, and
`pgm.py` when you need
the transform or inference details.

## Modules

| Module | Responsibility |
|---|---|
| `schema.py` | Immutable encoded names, sizes, and bin metadata. No policy objects. |
| `data.py` | Generic fixed-width and categorical encoding; knows no policy. |
| `<dataset>/encoding.py` | CSV path, dropped columns, and public bin bounds. |
| `<dataset>/policy_spec.py` | Threshold radii; every omitted attribute is full. |
| `_dense_solver.py` | Builds and inverts `L = P_G P_Gᵀ`; computes sensitivity and SELECT penalties. |
| `policy.py` | Product incidence, bounded/unbounded grounding, and transforms. |
| `_policy_checks.py` | Reference-value, round-trip, size-guard, and cache regression checks. |
| `pgm.py` | Adapter between project marginals and Private-PGM. |
| `aim.py` | Warm start plus ten SELECT–MEASURE–fit rounds. |
| `evaluation/metrics.py` | Three-way workload and range-query errors. |
| `studies/*` | Orchestration, saved-result analysis, figures, and reports. |

## One AIM run

`aim.run(true, domain, policy, rho, seed, use_policy, bounded)` performs:

1. **Warm start:** measure every one-way marginal. Under unbounded privacy it
   also measures the private row count.
2. **Ten rounds:** privately select a two-way marginal, measure it with noise,
   and refit the model using all measurements so far.
3. **Final fit:** run a longer Private-PGM fit and return the model.

The domain and policy are always explicit arguments. Graph caches use only the
domain sizes, thresholds, axes, and neighbour relation. Private-PGM caches use
the encoded domain, including names and sizes.

True one- and two-way marginals are cached process-locally. The cache avoids
repeated scans of large CSVs but does not affect releases or budget accounting.

## Policy integration

For a measured marginal, `policy.graph(S, domain, policy, bounded)` combines its
attribute graphs. It stores the signed incidence matrix as a SciPy
`csc_array`: every edge is a column with at most two nonzero entries. The
minimum-norm transform is therefore written directly as the mathematics:

```text
solve L z = x
return P_Gᵀ z
```

The result is measured with isotropic Gaussian noise in edge space.
`pgm.Transform` converts the same matrix to JAX's sparse `BCOO` representation,
giving Private-PGM the query and its autodiff-derived adjoint. Inference thus
compares predictions with measurements in the space where the noise was added.
This is the only integration point with Private-PGM; upstream `mbi` is not
forked.

The dense inverse is cached and limited to 7,000 cells. AIM builds transforms
only for one- and two-way marginals; it never forms a dataset’s full joint
table.

## Coordinate convention

Project code identifies a marginal by axis tuple, such as `(0, 3)`. Private-PGM
uses attribute names, such as `("age", "workclass")`. `pgm.clique` converts
between them without reordering axes. Order matters because both marginal cells
and product-graph edges use C-order layout.

## Privacy boundary

```text
mechanism/   may read real data and spend privacy budget
evaluation/  may use ground truth only to score a completed output
```

Nothing in `mechanism/` may import `evaluation/`. Only study runners use both;
analyzers and figure generators read saved JSON. Check the boundary with:

```bash
rg -n "import (metrics|analyze|figures)" experiment/mechanism/
```

No output means the boundary is intact.

## Checks

Run from the repository root with `PYTHONPATH` set:

```bash
export PYTHONPATH=experiment/mechanism:experiment/evaluation:experiment/studies

.venv/bin/python experiment/mechanism/schema.py
.venv/bin/python experiment/mechanism/data.py
.venv/bin/python experiment/mechanism/policy.py
.venv/bin/python experiment/mechanism/pgm.py
.venv/bin/python experiment/mechanism/aim.py
```

The exact Adult regression values are in
[`adult/POLICY.md`](../experiment/studies/policy_comparison/adult/POLICY.md#reference-values).

Do not simplify away these invariants:

- never build the full joint distribution;
- keep exact Blowfish sensitivity—it controls privacy noise;
- keep the mechanism/evaluation boundary;
- key caches by encoded domain and policy geometry; and
- keep 1,000 fitting iterations because the bounded-policy arm needs them.
