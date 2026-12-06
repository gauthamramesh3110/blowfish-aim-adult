# AGENTS.md

A research implementation of AIM under a Blowfish privacy policy, compared
with standard-DP AIM on Adult and BRFSS Diabetes at matched zCDP budgets.

## Commands

Run from the repository root. The experiment is a package; do not set
`PYTHONPATH`.

```bash
.venv/bin/python -m experiment.studies.run_all
.venv/bin/python -m experiment.studies.run_all --quick

.venv/bin/python -m experiment.studies.policy_comparison.run --quick
.venv/bin/python -m experiment.studies.policy_comparison.run
.venv/bin/python -m experiment.studies.policy_comparison.run --dataset diabetes --quick
.venv/bin/python -m experiment.studies.policy_comparison.run --dataset diabetes
.venv/bin/python -m experiment.studies.policy_comparison.analyze
.venv/bin/python -m experiment.studies.policy_comparison.analyze --full
.venv/bin/python -m experiment.studies.policy_comparison.figures

.venv/bin/python -m experiment.studies.theta_sweep.run --quick
.venv/bin/python -m experiment.studies.theta_sweep.analyze \
  experiment/studies/theta_sweep/adult/age/results/quick.json
.venv/bin/python -m experiment.studies.theta_sweep.figures
```

Use an isolated JAX cache for checks; never run two JAX processes against the
same cache.

```bash
.venv/bin/python -m experiment.checks.data_checks
.venv/bin/python -m experiment.checks.policy_checks
BLOWFISH_JAX_CACHE=/tmp/blowfish-pgm-checks .venv/bin/python -m experiment.checks.pgm_checks
BLOWFISH_JAX_CACHE=/tmp/blowfish-aim-checks .venv/bin/python -m experiment.checks.aim_checks
```

The exact sensitivity/penalty values in
`experiment/studies/policy_comparison/adult/POLICY.md` must not drift.

## Privacy boundary

`experiment/mechanism/` is the private mechanism. `experiment/evaluation/`
uses ground truth only to score a completed model. Nothing in `mechanism/` may
import `evaluation/`; only study runners import both.

```bash
rg -n 'experiment\.evaluation|from experiment\.evaluation' experiment/mechanism
```

## Architecture

| Module | Role |
|---|---|
| `mechanism/data.py` | Named `Domain` and vectorized Pandas CSV encoding. |
| `<dataset>/encoding.py` | CSV path, dropped columns, public fixed-width bins. |
| `<dataset>/policy_spec.py` | Name-to-threshold dictionary; omitted attributes are full. |
| `mechanism/policy.py` | Explicit CSC `P_G`, grounding, inverse Laplacian, exact sensitivity. |
| `mechanism/pgm.py` | Named marginal projection and the `PolicyQuery` hook into `mbi`. |
| `mechanism/aim.py` | Warm start and ten SELECT-MEASURE-refit rounds. |
| `evaluation/metrics.py` | Three-way workload and range-query errors. |
| `evaluation/results.py` | Readable JSON to run, metric, and selection tables. |
| `studies/sweep.py` | Dataset loading, resume filtering, and JSON checkpoints. |
| `studies/run_all.py` | Parallel coordinator for the three independent sweeps. |
| `studies/plotting.py` | Shared Seaborn theme, ratio heatmaps, and figure output. |
| `checks/` | Regression code kept out of runtime modules. |

Marginals are named everywhere, for example `("age", "income")`; numeric axis
tuples no longer exist. Encoding and policy remain separate. Thresholds are
plain dictionaries and every omitted attribute receives a full graph.

`policy.py` explicitly creates every CSC source/target edge column in C-order.
Do not introduce Kronecker products. Supported threshold/full graphs are
connected, so bounded `P_G` has one anchor column and unbounded `P_G` has one
ground column per cell.

Nothing forms the joint domain. The dense inverse is limited to 7,000 cells and
is used only for one- and two-way marginals. Sensitivity is exact effective
resistance, never an approximation.

Private-PGM receives `LinearMeasurement` objects. Standard measurements use
`Factor.datavector`; policy measurements use `PolicyQuery = P_G.T L^-1`. Noise
and residuals therefore live in the same space. `pgm.project` works for fitted
models, while `pgm.Data` caches exact true marginals.

Saved sweeps are pretty-printed JSON with `domain`, `encoding`, `thresholds`,
`grid`, and `runs`. Relations and measurement kinds are strings, range errors
and selected cliques use attribute names, and derived fields are not stored.
Analyzers create temporary long-form Pandas tables from this JSON; these tables
are never a second saved result format.

## Things that will bite you

- Never share a JAX cache between concurrent processes.
- Keep `jax.disable_jit()` around marginal projection; fitting stays jitted.
- Keep `iters=1000` until convergence is recalibrated.
- Under unbounded DP, the row count is private and consumes budget.
- Budget accounting is zCDP: Gaussian `rho=1/(2 sigma^2)`, exponential
  `rho=epsilon^2/8`.
- Preserve named-clique order because both `mbi` and the CSC construction are
  order-sensitive.

## Results and docs

Study results live with their study under `results/`. The committed sweeps use
the current mechanism and readable JSON format. Mechanism changes require
rerunning the affected sweeps or explicitly marking their results stale.

Read `docs/ARCHITECTURE.md`, the policy-comparison README, dataset `POLICY.md`
files, and the relevant `RESULT.md` before changing behavior.
