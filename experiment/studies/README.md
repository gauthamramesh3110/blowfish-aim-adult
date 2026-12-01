# Studies

Studies are organized by question first so each study's shared runner,
analyzer, and figure code has one obvious home. Dataset- and attribute-specific
declarations, results, and interpretation live beneath that study.

| Study | Dataset / attribute instances |
|---|---|
| [Policy comparison](policy_comparison/README.md) | [Adult](policy_comparison/adult/POLICY.md), [Diabetes](policy_comparison/diabetes/POLICY.md) |
| [Theta sweep](theta_sweep/README.md) | [Adult age](theta_sweep/adult/age/README.md) |
| [Workload frontier](workload_frontier/README.md) | Adult age θ=1, mixed range and cell workload |
| [Rectangle frontier](rectangle_frontier/README.md) | Adult, rectangles over the six ordered attributes and three-way cells |

Exploratory October–November 2026 studies are in [`archive/`](archive/README.md).

Shared private mechanism code lives in `experiment/mechanism/`; ground-truth
metrics live in `experiment/evaluation/`.

Run every command from the repository root with `.venv/bin/python -m` and the
module name shown in each study README. No `PYTHONPATH` setup is required.

Run all three committed sweeps concurrently with:

```bash
.venv/bin/python -m experiment.studies.run_all
```

Use `--quick` for a smoke test or `--resume` to resume all three checkpoints.
The coordinator gives each subprocess a distinct JAX cache and each study
continues to own its result file.

Only study runners import both the mechanism and evaluation layers. Analyzers
and figure generators read saved JSON, normalize it into temporary long-form
Pandas tables, and share a small Seaborn presentation layer. JSON remains the
only saved result format.
