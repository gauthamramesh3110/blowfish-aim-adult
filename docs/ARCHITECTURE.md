# Architecture

## Data flow

```text
<dataset>/encoding.py -> data.encode() -> records + named Domain
<dataset>/policy_spec.py -------------> threshold dictionary
                                              |
aim.run() -> policy.graph() -> explicit sparse P_G
    |
    +-> pgm.fit() -> Private-PGM model
                          |
                     metrics.py
                          |
              <dataset>/results/sweep.json
```

The private mechanism has four runtime modules:

| Module | Responsibility |
|---|---|
| `data.py` | Named domain plus vectorized Pandas CSV encoding. |
| `policy.py` | Explicit CSC policy matrix, grounding, exact sensitivity, and inverse Laplacian. |
| `pgm.py` | The small adapter from named marginals and policy queries to `mbi`. |
| `aim.py` | Warm start and ten SELECT-MEASURE-refit rounds. |

Regression code lives under `experiment/checks/`; study orchestration and saved
results live under `experiment/studies/`.

## Experimental strategy optimization (opt-in)

`aim.run_optimized()` delegates to `optimized_aim.py`. `strategy.py` searches a
public graph-to-isotropic covariance family, exactly calibrating the whitened
query operator against every protected marginal edge. `pgm.MatrixQuery` fits
these measurements in their actual release space. Original `aim.run()` and
its eager projection default remain intact, so historical sweeps remain valid.
New study results are under `experiment/studies/archive/strategy_optimization/`, with
an advance protocol, isolated development/confirmation seeds, source hashes,
package lock, raw three-way errors and range errors, and reproducible figures.

Experimental variants admit three-way marginal graphs up to 256 cells; they
retain the 7000-cell hard solver limit and never construct the full joint domain.
Both graph and optimized controls use the same candidates and 32 MiB junction
tree parameter guard. Their one-way warm start uses the original graph releases.
The residual variant measures the orthogonal complement of already measured
one-way directions; a completeness check verifies these two parts span a full
marginal. `projection.Projector` is an exact NumPy execution path for repeated
queries of the fitted model, verified against eager JAX, not an approximation.

See the study PROTOCOL.md for privacy accounting, finite-family limitations,
range-surrogate versus final-range distinction, and standard-DP information
controls. These experimental additions do not replace the established sweeps.

## Named cliques

Every marginal is named by attributes, for example `("age", "income")`.
The same tuple is used by policy graphs, AIM, Private-PGM, evaluation, saved
selections, analyzers, and figures. There is no numeric-axis representation to
translate or decode. Tuple order remains significant and follows the CSV/domain
order used to flatten marginal cells in C-order.

## Policy matrix

`policy.py` constructs the product incidence explicitly. For each attribute
edge, it adds one CSC column connecting the corresponding source and target
cells in every remaining coordinate. No Kronecker products or implicit tensor
operators are used.

All supported attribute graphs are connected: a threshold graph has radius at
least one, while a full graph joins every pair. Their Cartesian products are
therefore connected. The full-rank policy matrix is

```text
bounded:    P_G = [incidence | one anchor at the first cell]
unbounded:  P_G = [incidence | one ground edge per cell]
```

For a marginal `x`, the released policy representation is

```text
L^-1 = inverse(P_G P_G^T)
Q_G  = P_G^T L^-1
x_G  = Q_G x
```

`Q_G` is the minimum-norm right inverse used by `PolicyQuery`; the rectangular
matrix `P_G` itself is never inverted.

The exact sensitivity is the maximum effective resistance over protected
neighbor edges, plus ground edges under unbounded privacy. The dense inverse is
limited to 7,000 cells; AIM only requests one- and two-way graphs and never
forms the dataset's full joint domain.

## Private-PGM

`pgm.Data` wraps the true `mbi.Dataset` and caches exact requested marginals.
Fitted models are projected through the same named-clique interface.

Standard measurements use `Factor.datavector`. Policy measurements use
`PolicyQuery`, the JAX form of `P_G^T L^-1`. `LinearMeasurement` compares the
model prediction and noisy observation in the same space where noise was added;
JAX supplies the adjoint by autodiff. Upstream `mbi` is unchanged.

Marginal projection deliberately runs under `jax.disable_jit()` because changing
clique sets otherwise causes repeated one-use compilations. Mirror descent stays
jitted. Persistent cache settings are configured at the top of `pgm.py`.

## AIM state

One `Measurement` object contains a clique's noisy values, standard deviation,
policy graph, and repeat count. Repeated equal-variance observations are averaged
and their standard deviation is divided by the square root of the repeat count,
which is exactly the previous least-squares objective.

Arms are named explicitly by `relation` (`bounded` or `unbounded`) and
`measurement` (`standard` or `policy`); the code and saved data contain no
boolean arm encoding.

## Result format

Every sweep is one pretty-printed JSON document:

```text
study, dataset
domain, encoding, thresholds
grid (rho, seeds, relations, measurements)
sweep (theta study only)
runs
```

Each run uses named selections and named `range_error` blocks. Checkpointing
atomically rewrites this small document after each completed run. The committed
sweeps use this schema directly and contain no derived or historical fields.

`evaluation.results.tables()` turns that document into three long-form Pandas
views for reporting: one row per run, one row per metric, and one row per
selected clique. JSON remains the saved format; the tables exist only while an
analyzer or figure generator is running. Seaborn consumes the same metric table
used by the text reports, so aggregation logic is not duplicated in plots.

`studies.sweep.run_cases()` contains resume filtering, progress, and atomic
checkpointing, while each study runner still declares its cases, evaluation,
and result rows explicitly.

`studies.run_all` can launch the two dataset sweeps and the theta sweep as three
independent subprocesses. Each process keeps its existing sequential case loop,
owns one result file, and uses a distinct JAX cache.

## Privacy boundary

```text
mechanism/   reads private data and spends privacy budget
evaluation/  reads ground truth only to score a completed model
```

Nothing in `mechanism/` imports `evaluation/`. Only study runners use both.
Analyzers and figures read JSON without importing the mechanism. Shared figure
theme, heatmap, and SVG/PDF output code lives in `studies/plotting.py`.

## Checks

Run from the repository root; no `PYTHONPATH` is required:

```bash
.venv/bin/python -m experiment.checks.data_checks
.venv/bin/python -m experiment.checks.policy_checks
BLOWFISH_JAX_CACHE=/tmp/blowfish-pgm-checks .venv/bin/python -m experiment.checks.pgm_checks
BLOWFISH_JAX_CACHE=/tmp/blowfish-aim-checks .venv/bin/python -m experiment.checks.aim_checks
```

Do not simplify away exact sensitivity, the mechanism/evaluation boundary,
unbounded row-count measurement, eager projections, or the calibrated fitting
iterations without a replacement study.
