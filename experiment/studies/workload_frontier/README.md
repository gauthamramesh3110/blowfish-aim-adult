# Workload frontier

Standard-DP AIM and Blowfish AIM (age θ=1) optimise the same mixture of
age-range and three-way cell queries. The mixing weight α runs from 0 (cells
only) to 1 (ranges only). Each arm traces a frontier of range error against
cell error. The [protocol](PROTOCOL.md) fixes the design, hypotheses, and
interpretation rules. The [result](RESULT.md) reports the outcome.

| File | Role |
|---|---|
| [`run.py`](run.py) | Checks, α=0 pilot, and the 150-fit sweep |
| [`analyze.py`](analyze.py) | Tables and figures in `analysis/` |
| [`../../mechanism/range_workload.py`](../../mechanism/range_workload.py) | Public range operator and noise penalty |
| [`../../mechanism/adaptive_aim.py`](../../mechanism/adaptive_aim.py) | Adaptive AIM with the mixed selection score (`range_weight`) |
| [`../../evaluation/range_workload.py`](../../evaluation/range_workload.py) | `E_C`, `E_R`, and 1-D range metrics on fitted models |

Windows Application Control blocks JAX's native DLL on this PC, so fits run in
Ubuntu (WSL) with the existing interpreter, from the repository root:

```bash
tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.workload_frontier.run --check
tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.workload_frontier.run --pilot
tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.workload_frontier.run --sweep --workers 4
tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.workload_frontier.analyze
```

Each worker uses its own JAX cache. Cases resume when their metadata matches.
