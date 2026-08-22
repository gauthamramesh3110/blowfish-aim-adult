# Threshold-radius sweep

This study varies the threshold radius of one ordered attribute while holding
the dataset, privacy budget, neighbour relation, AIM settings, and all other
attribute policies fixed. It measures range-query error on the swept attribute
and records how often AIM selects a marginal containing that attribute.

The shared runner is dataset- and attribute-agnostic. Dataset declarations
come from `policy_comparison/<dataset>/dataset.py`; a sweep changes an immutable
schema copy in memory and never edits that declaration. Each concrete sweep
keeps its interpretation and figures under `<dataset>/<attribute>/`.

Current instance: [Adult age](adult/age/README.md).

## Run

From the repository root:

```bash
export PYTHONPATH=experiment/mechanism:experiment/evaluation:experiment/studies

# Adult age (the defaults).
.venv/bin/python experiment/studies/theta_sweep/run.py --quick
.venv/bin/python experiment/studies/theta_sweep/analyze.py \
  experiment/results/theta_sweep/adult/age/quick.json
.venv/bin/python experiment/studies/theta_sweep/figures.py

# The same code can target another declared ordered attribute.
.venv/bin/python experiment/studies/theta_sweep/run.py \
  --dataset diabetes --attribute bmi --quick
```

Without `--thetas`, the runner derives a compact grid from the attribute's
domain and includes its declared radius and complete-graph radius. Quick mode
uses seed 0, bounded privacy, and radii 1, current, and complete. Saved results
live under `experiment/results/theta_sweep/<dataset>/<attribute>/`.
