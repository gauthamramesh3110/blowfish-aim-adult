# Threshold-radius sweep

This study varies the threshold radius of one ordered attribute while holding
the dataset, privacy budget, neighbor relation, AIM settings, and all other
attribute policies fixed. It measures range-query error on the swept attribute
and records how often AIM selects a marginal containing that attribute.

The shared runner is dataset- and attribute-agnostic. Encoding comes from
`policy_comparison/<dataset>/encoding.py`, while base radii come from
`policy_spec.py`. A sweep replaces one radius in memory; encoded records and
the domain stay unchanged. Each concrete sweep keeps its interpretation and
figures under `<dataset>/<attribute>/`.

Current instance: [Adult age](adult/age/README.md).

## Run

From the repository root:

```bash
# Adult age (the defaults).
.venv/bin/python -m experiment.studies.theta_sweep.run --quick
.venv/bin/python -m experiment.studies.theta_sweep.analyze \
  experiment/studies/theta_sweep/adult/age/results/quick.json
.venv/bin/python -m experiment.studies.theta_sweep.figures

# The same code can target another declared ordered attribute.
.venv/bin/python -m experiment.studies.theta_sweep.run \
  --dataset diabetes --attribute bmi --quick
```

Without `--thetas`, the runner derives a compact grid from the attribute's
domain and includes its declared radius and complete-graph radius. Quick mode
uses seed 0, bounded privacy, and radii 1, current, and complete. Saved results
live under
`experiment/studies/theta_sweep/<dataset>/<attribute>/results/`, beside the
attribute-specific study documentation and figures.

At the complete-graph radius, the swept attribute's graph becomes full; other
attribute policies remain unchanged. The policy arm also continues to measure
the graph's minimum-norm edge representation, so it is not algorithmically
identical to the direct-count standard-DP arm.
