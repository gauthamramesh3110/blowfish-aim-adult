# Three-way measurement strategy study

Run from `blowfish-aim-adult`. The original `aim.run` remains the default.
It is this repository's fixed-round AIM variant, not the complete adaptive
algorithm in the published AIM paper. Comparisons here do not establish an
advantage over full upstream AIM.
The new `aim.run_optimized` supports public strategy optimization, eligible
three-way measurements, a junction-tree size cap, and explicit budget shares.
All arms share the existing encoding; policy arms retain the existing Blowfish policy. See [protocol](PROTOCOL.md),
[results](REPORT.md), and [frozen confirmation configuration](freeze.json).

## What the arms isolate

| Arm | Candidates | Measurements | Purpose |
|---|---|---|---|
| standard | Original two-way | Standard DP | Original contextual reference |
| policy | Original two-way | Original graph | Original Blowfish reference |
| graph2 | Two-way | Graph | Controlled two-way reference |
| optimized2 | Two-way | Public covariance search | Strategy adaptation on pairs |
| graph3 | Two + eligible three-way | Graph | Richer information control |
| optimized3 | Two + eligible three-way | Public covariance search | Strategy adaptation on same candidates |
| standard3 | Two + eligible three-way | Standard DP | Separate information gain from policy gain |
| residual3 | Two + eligible three-way | Optimized interaction directions | Exploratory decomposition; not recommended on range results |

Eligible three-way tables have at most 256 cells. Controlled methods have the
same 32 MiB model cap, ten rounds, 1000 fitting iterations per round and 5000
final iterations. `standard` and `policy` always retain the original
10/45/45 budget split. The other arms honor `--warm-share` and `--selection-share`.
Exact projection and model-size checks make the study practical without reducing
fitting iterations or approximating workload marginals.

The confirmed practical configuration is `graph3`. Despite the API name,
it explicitly disables the covariance search, whose added utility was small:

```python
from experiment.mechanism import aim

model, selected, diagnostics = aim.run_optimized(
    true, domain, thresholds, rho=0.04, seed=10,
    relation="bounded", optimized=False, three_way=True,
    warm_share=0.3, selection_share=0.1,
    rounds=10, iters=1000, max_three_cells=256, max_model_mb=32,
)
```

`true`, `domain`, and `thresholds` are the existing encoded dataset inputs.
Set `optimized=True` to reproduce the controlled covariance-search arm.
Deployment requires private randomness rather than a disclosed benchmark seed.

## Windows commands

The installed environment is `.venv`; `requirements-lock.txt` records its actual
versions. Each simultaneous process requires a distinct JAX cache.

```powershell
$env:BLOWFISH_JAX_CACHE='.jaxcache-strategy-reproduce-adult'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
./.venv/Scripts/python.exe -u -m experiment.studies.archive.strategy_optimization.run `
  --dataset adult --phase reproduction --rhos 0.0025 0.01 0.04 `
  --seeds 10 11 12 13 14 --arms policy graph3 optimized3 standard3 `
  --warm-share 0.3 --selection-share 0.1
```

Repeat with `--dataset diabetes` and a different cache. Choose a new phase or
explicit `--out`: existing result documents are never overwritten. `--resume`
requires exactly matching settings and source fingerprints. When splitting a
phase into seed chunks, use distinct output paths; analysis joins them and
rejects repeated seed/arm cases. `--skip-existing` skips completed cases in other
documents of the same phase. `--reuse-baselines` reuses only matched development
references, explicitly marked; they are not fresh replications.

The example writes a new `reproduction` phase. Analyze those new runs with
`analyze --phases reproduction`. The commands below instead regenerate the
figures/report of the saved development and confirmation study.

```powershell
./.venv/Scripts/python.exe -m experiment.studies.archive.strategy_optimization.analyze `
  --phases development allocation-development confirmation range-priority-development
./.venv/Scripts/python.exe -m experiment.studies.archive.strategy_optimization.public_diagnostics
./.venv/Scripts/python.exe -m experiment.studies.archive.strategy_optimization.audit
./.venv/Scripts/python.exe -m experiment.studies.archive.strategy_optimization.report

$env:BLOWFISH_JAX_CACHE='.jaxcache-strategy-checks'
./.venv/Scripts/python.exe -m experiment.checks.strategy_checks
./.venv/Scripts/python.exe -m experiment.checks.projection_checks
./.venv/Scripts/python.exe -m experiment.checks.model_guard_checks
```

`artifact_checks.py` checks exported PDF fonts, SVG text, PNG resolution and
report links. Run it with the Codex bundled Python (Pillow and pypdf), or an
environment containing those packages; they are QA dependencies, not mechanism
dependencies. It writes `analysis/artifact_checks.json`. Inspect the PNGs after
any plotting changes; the file check does not replace visual inspection.

## Artifacts and interpretation

Raw `adult/results/` and `diabetes/results/` JSON includes all individual three-way
errors, range strata, selections, source/data hashes, privacy ledgers, settings,
and environment. Each new result document has a neighboring source ZIP.
Earlier development code is also in `development-source-v1.zip`.

`analysis/` contains run-level CSV, paired contrasts, range comparisons and
PNG/SVG/PDF figures with a caption/provenance manifest. Seeds are the replication
unit. Confidence intervals describe algorithm randomness on these two datasets;
tables and cells are not independent replicates. No sampled synthetic CSV is
evaluated here: workload and interval metrics score the fitted PGM directly.

The range guard is a **public per-measurement noise surrogate**. It does not
guarantee final model range preservation. Bounded full-domain intervals equal
the public total; full-total-only strata are retained in raw errors but omitted
from preservation ratios. Strategy optimization is a finite covariance search,
not a globally optimal matrix mechanism. See REPORT.md for negative findings,
absolute range errors, attribution limits, and privacy scope.

The privacy proof is conditional on a fixed public encoded domain and policy
(and a public total for bounded adjacency). The legacy CSV encoder factorizes
observed categorical values; a deployment must supply a public category schema
or privatize domain discovery. This benchmark does not certify that discovery.
