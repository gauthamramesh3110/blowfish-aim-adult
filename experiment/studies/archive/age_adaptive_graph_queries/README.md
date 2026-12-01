# Adult adaptive AIM with graph-derived queries

The [implementation plan](../../../../docs/research/ADAPTIVE_AIM_GRAPH_DERIVED_QUERIES_PLAN.md)
defines the weighted-count bank, expected workload gain per privacy cost, and
privacy bound for selection. The original three-way cell L1 workload is shared
by standard DP with a mixed bank, Blowfish with the same bank, and Blowfish
with direct marginals only. The benchmark uses the previous 17-bin Adult age
encoding and five matched seeds at each budget.

Run from the repository root. Use a separate JAX compilation cache for each
concurrent process. The PowerShell commands use the repository's Windows
environment. An Ubuntu environment with the study's pinned requirements can
run the same modules with its own Python executable.

```powershell
$env:BLOWFISH_JAX_CACHE = '.jaxcache-strategy-graph-query-checks'
.venv/Scripts/python.exe -B -m experiment.checks.graph_query_aim_checks
$env:BLOWFISH_JAX_CACHE = '.jaxcache-strategy-graph-query-adult'
.venv/Scripts/python.exe -B -m experiment.studies.archive.age_adaptive_graph_queries.run --seed 10 --arm blowfish_mixed
.venv/Scripts/python.exe -B -m experiment.studies.archive.age_adaptive_graph_queries.run --rho 0.01
.venv/Scripts/python.exe -B -m experiment.studies.archive.age_adaptive_graph_queries.run --rho 0.0025 0.04
.venv/Scripts/python.exe -B -m experiment.studies.archive.age_adaptive_graph_queries.analyze
```

The runner validates and resumes individual cases under **results/theta-4**.
Use the same **--theta** in the runner and analyzer when changing the threshold.
Public Adult lookahead diagnostics appear separately from the mechanism ledger.
The analyzer verifies data and source hashes and emits run-level metrics, means,
paired intervals, and the three-panel error figure under **analysis/theta-4**.
Pass **--rho 0.01** to analyze the pilot alone.
