# Age threshold study

This focused study holds the zCDP budget `rho` constant and changes only the
threshold radius of age's Blowfish policy graph. It evaluates the final model
on the existing age-range strata and records how often AIM selects a marginal
containing age.

The study is isolated from the primary 2 x 2 sweep:

- `run.py` creates immutable schema variants in memory; it does not modify
  `datasets/adult.py` or mechanism code.
- `analyze.py` reads the study JSON only and never imports the mechanism.
- `figures.py` writes study-local report figures under `docs/figures/age_theta/`.
- `AGE_THETA_RESUME.md` records the interpretation of the current bounded study.
- results live under `experiment/results/age_theta/`.

From the project root, with the usual `PYTHONPATH`:

```bash
export PYTHONPATH=experiment/mechanism:experiment/evaluation

# Four-run smoke check: bounded, seed 0, theta 1/7/72 plus standard.
.venv/bin/python experiment/studies/age_theta/run.py --quick
.venv/bin/python experiment/studies/age_theta/analyze.py \
  experiment/results/age_theta/quick.json

# Recommended first sweep: bounded only, 45 runs.
.venv/bin/python experiment/studies/age_theta/run.py --relations bounded

# Continue a compatible checkpoint after interruption.
.venv/bin/python experiment/studies/age_theta/run.py \
  --relations bounded --resume

# Full default study: both relations, 90 runs.
.venv/bin/python experiment/studies/age_theta/run.py
.venv/bin/python experiment/studies/age_theta/analyze.py
.venv/bin/python experiment/studies/age_theta/figures.py
```

Defaults are `rho=0.16`, five seeds, and theta values
`1, 2, 4, 7, 10, 20, 40, 72`. Standard-DP AIM is run once per relation and seed,
because it does not use the policy graph. Progress is checkpointed after every
run. The runner defaults to `.jaxcache-age-theta`, separate from the primary
sweep's compilation cache.

## Interpretation

Constant `rho` means constant formal privacy budget, but not identical privacy
semantics: increasing theta directly protects more age substitutions. The
result is therefore a policy-strength/utility curve.

Age is encoded by observed-value rank. Theta and range widths are consequently
measured in observed-rank steps, not necessarily literal years.
