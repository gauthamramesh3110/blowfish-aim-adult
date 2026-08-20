# Studies

| Study | Question | Report |
|---|---|---|
| [Policy comparison](policy_comparison/) | How does policy-aware AIM compare with standard-DP AIM under bounded and unbounded privacy? | [Adult](policy_comparison/adult/RESULT.md), [Diabetes](policy_comparison/diabetes/RESULT.md) |
| [Age threshold](age_theta/) | How does changing the protected age radius affect range-query utility? | [Result](age_theta/RESULT.md) |

Each study owns its runner, analyzer, figures, and interpretation. Shared
private mechanism code lives in `experiment/mechanism/`; ground-truth metrics
live in `experiment/evaluation/`.

Run every command from the repository root with:

```bash
export PYTHONPATH=experiment/mechanism:experiment/evaluation
```

Only study runners import both the mechanism and evaluation layers. Analyzers
and figure generators read saved JSON.
