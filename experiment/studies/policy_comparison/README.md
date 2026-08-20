# Policy comparison study

This is the primary 2 x 2 experiment. It compares standard-DP AIM with
policy-aware AIM under both bounded and unbounded neighbouring-dataset rules,
holding budgets, seeds, preprocessing, workload, and model settings fixed.

The study follows the same layout as the focused age-threshold study:

- `run.py` orchestrates the private mechanism and ground-truth evaluation.
- `analyze.py` reads saved JSON only and never imports the mechanism.
- `figures.py` writes study-local figures under
  `docs/figures/policy_comparison/<dataset>/`.
- `ADULT_RESUME.md` and `DIABETES_RESUME.md` record the interpretations of the
  saved sweeps.
- results live under `experiment/results/policy_comparison/<dataset>/`.

From the project root, with the usual `PYTHONPATH`:

```bash
export PYTHONPATH=experiment/mechanism:experiment/evaluation

# Four-run smoke check: largest budget, seed 0, all four configurations.
.venv/bin/python experiment/studies/policy_comparison/run.py --quick
.venv/bin/python experiment/studies/policy_comparison/analyze.py \
  experiment/results/policy_comparison/adult/quick.json

# Inspect or render the saved 100-run sweep.
.venv/bin/python experiment/studies/policy_comparison/analyze.py
.venv/bin/python experiment/studies/policy_comparison/analyze.py --full
.venv/bin/python experiment/studies/policy_comparison/figures.py

# Full sweep: five budgets x four configurations x five seeds.
.venv/bin/python experiment/studies/policy_comparison/run.py
```

The default dataset is `adult`; pass `--quick` for a four-configuration smoke
check. Adult and Diabetes are siblings under both result and figure roots. The
Diabetes commands are:

```bash
.venv/bin/python experiment/studies/policy_comparison/run.py \
  --dataset diabetes --quick
.venv/bin/python experiment/studies/policy_comparison/run.py \
  --dataset diabetes
.venv/bin/python experiment/studies/policy_comparison/analyze.py \
  experiment/results/policy_comparison/diabetes/sweep.json
.venv/bin/python experiment/studies/policy_comparison/figures.py \
  experiment/results/policy_comparison/diabetes/sweep.json \
  --out-dir docs/figures/policy_comparison/diabetes
```

Quick results are kept separate from saved full sweeps and ignored by Git.

## Diabetes policy

The three-class diagnosis, income, sex, and every binary health indicator use
full graphs. The local relaxations are limited to naturally ordered non-target
axes: BMI has threshold 2; general health, age bands, and education have
threshold 1; mental- and physical-health day counts have threshold 3. No
partition graph publishes a health or socioeconomic block. See
`datasets/diabetes.py` for the executable declaration and
`DIABETES_RESUME.md` for the measured result.

## Interpretation

The two axes answer different questions. `bounded` selects replace-one-row
versus add/remove-one-row neighbours. `use_policy` selects direct marginal
counts versus the Blowfish graph transform. Comparisons are meaningful only
within the same neighbour relation and privacy budget.
