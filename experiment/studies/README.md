# Studies

Studies are organized by question first so each study's shared runner,
analyzer, and figure code has one obvious home. Dataset- and attribute-specific
declarations, results, and interpretation live beneath that study.

| Study | Dataset / attribute instances |
|---|---|
| [Policy comparison](policy_comparison/README.md) | [Adult](policy_comparison/adult/POLICY.md), [Diabetes](policy_comparison/diabetes/POLICY.md) |
| [Theta sweep](theta_sweep/README.md) | [Adult age](theta_sweep/adult/age/README.md) |

Shared private mechanism code lives in `experiment/mechanism/`; ground-truth
metrics live in `experiment/evaluation/`.

Run every command from the repository root with `.venv/bin/python -m` and the
module name shown in each study README. No `PYTHONPATH` setup is required.

Only study runners import both the mechanism and evaluation layers. Analyzers
and figure generators read saved JSON, normalize it into temporary long-form
Pandas tables, and share a small Seaborn presentation layer. JSON remains the
only saved result format.
