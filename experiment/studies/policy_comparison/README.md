# Policy comparison study

This is the primary 2 x 2 experiment. It compares standard-DP AIM with
policy-aware AIM under both bounded and unbounded neighbouring-dataset rules,
holding budgets, seeds, preprocessing, workload, and model settings fixed.

The study follows the same layout as the focused age-threshold study:

- `run.py` orchestrates the private mechanism and ground-truth evaluation.
- `analyze.py` reads saved JSON only and never imports the mechanism.
- `figures.py` writes study-local figures under
  `docs/figures/policy_comparison/`.
- `RESULTS.md` records the interpretation of the saved sweep.
- results live under `experiment/results/policy_comparison/`.

From the project root, with the usual `PYTHONPATH`:

```bash
export PYTHONPATH=experiment/mechanism:experiment/evaluation

# Four-run smoke check: largest budget, seed 0, all four configurations.
.venv/bin/python experiment/studies/policy_comparison/run.py --quick
.venv/bin/python experiment/studies/policy_comparison/analyze.py \
  experiment/results/policy_comparison/quick.json

# Inspect or render the saved 100-run sweep.
.venv/bin/python experiment/studies/policy_comparison/analyze.py
.venv/bin/python experiment/studies/policy_comparison/analyze.py --full
.venv/bin/python experiment/studies/policy_comparison/figures.py

# Full sweep: five budgets x four configurations x five seeds.
.venv/bin/python experiment/studies/policy_comparison/run.py
```

The default dataset is `adult`; pass `--dataset adult5` to exercise the same
study on the smaller schema. The quick result is kept separate from the saved
full sweep and is ignored by Git.

## Interpretation

The two axes answer different questions. `bounded` selects replace-one-row
versus add/remove-one-row neighbours. `use_policy` selects direct marginal
counts versus the Blowfish graph transform. Comparisons are meaningful only
within the same neighbour relation and privacy budget.
