# Rectangle frontier

Standard-DP AIM and Blowfish AIM optimise a mixture of rectangle queries and
three-way cell queries on Adult. The rectangles span the 15 pairs of ordered
attributes, all of which have threshold graphs. The mixing weight α runs from
0 (cells only) to 1 (rectangles only). The [protocol](PROTOCOL.md) fixes the
design, hypotheses, and interpretation rules. The [result](RESULT.md) reports
the outcome.

At ρ=0.01, Blowfish's rectangle error is 0.55× standard DP's, with equal cell
error. Raising α did not help either arm.

| File | Role |
|---|---|
| [`run.py`](run.py) | Checks, pilot, and the 90-fit sweep |
| [`analyze.py`](analyze.py) | Hypothesis tables and figures in `analysis/` |
| [`../../mechanism/range_workload.py`](../../mechanism/range_workload.py) | Range view and separable noise penalty |
| [`../../mechanism/adaptive_aim.py`](../../mechanism/adaptive_aim.py) | Adaptive AIM with the mixed selection score (`range_weight`) |
| [`../../evaluation/range_workload.py`](../../evaluation/range_workload.py) | `E_C`, `E_R`, rectangle MAE by area, and 1-D range metrics |

Windows Application Control blocks JAX's native DLL on this PC, so fits run in
Ubuntu (WSL) with the existing interpreter, from the repository root:

```bash
tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.rectangle_frontier.run --check
tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.rectangle_frontier.run --pilot
tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.rectangle_frontier.run --sweep --workers 4
tmp/graph-query-runtime/venv/bin/python -B -m experiment.studies.rectangle_frontier.analyze
```

Each worker uses its own JAX cache and, on Linux, a disjoint set of cores.
Cases resume when their metadata matches. The 90 fits took about 8 CPU-hours in
total, roughly 2 hours of wall time with four workers. Fits at ρ=0.04, α=0 took up to 19 minutes each.
