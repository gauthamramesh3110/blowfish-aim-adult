# Experiment studies

Each study owns its runner, saved-result analyzer, figure generator,
reproduction notes, and interpretation. Mechanism code remains shared under
`experiment/mechanism/`; JSON readers and ground-truth metrics remain shared
under `experiment/evaluation/`.

| study | purpose | results | figures |
|---|---|---|---|
| [`policy_comparison/`](policy_comparison/) | Bounded/unbounded × standard/policy comparison on Adult and Diabetes | `experiment/results/policy_comparison/` | `docs/figures/policy_comparison/` |
| [`age_theta/`](age_theta/) | Fixed-budget sensitivity to age's threshold radius | `experiment/results/age_theta/` | `docs/figures/age_theta/` |

Run every command from the repository root with:

```bash
export PYTHONPATH=experiment/mechanism:experiment/evaluation
```

The runners are the only study files allowed to import both the mechanism and
evaluation metrics. Analyzers and figure generators consume saved JSON only.
