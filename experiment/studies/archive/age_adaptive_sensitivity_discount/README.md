# Adult adaptive AIM with a banked sensitivity discount

Third arm of the Adult adaptive AIM comparison, specified in
`docs/research/ADAPTIVE_AIM_SENSITIVITY_DISCOUNT_HANDOFF_2026-11-11.md`.
The two controls (`standard_dp`, `threshold_graph`) are imported unchanged
from `experiment/studies/archive/age_adaptive_aim/results/cases/`.

Arm `threshold_graph_sensitivity_discount` is ordinary Blowfish adaptive AIM
(age theta = 1, bounded, public N) except that an age-containing marginal C is
measured with

```text
actual_measure_rho(C) = b * min(1, Delta_BF(C)^2 / Delta_DP^2),  Delta_DP = sqrt(2)
```

where b is the schedule's nominal measurement budget. The difference is never
charged, so it stays in the single global zCDP ledger for later rounds. With
the full discount the Gaussian variance per measured coordinate equals DP's
at budget b. This is a variance-ratio heuristic tied to the current transform
normalization, not an accuracy match.

SELECT is never discounted. SELECT penalties, annealing, and the model-size
allowance use each candidate's actual cost. The terminal round splits the
remainder 10/90 with no discount.

```powershell
.venv/Scripts/python.exe -B -m experiment.studies.archive.age_adaptive_sensitivity_discount.run
.venv/Scripts/python.exe -B -m experiment.studies.archive.age_adaptive_sensitivity_discount.analyze
```

The runner checks pricing, confirms that `discount=0` reproduces a saved
ordinary-Blowfish run, pilots rho = 0.01 seed 10, then runs three budget
workers with separate JAX caches. Every saved ledger is recomputed from its
public schedule before saving and again by the analyzer. The analyzer
rechecks the controls' source and dataset hashes before importing them.

Outputs: `results/cases/`, `results/adult.json`, and in `analysis/` the
three-arm figure, `summary.csv`, `run_metrics.csv`, and `paired_contrasts.csv`
(discount arm minus each control, descriptive unadjusted 95% t intervals over
five paired algorithm seeds on one dataset).

"Saved against nominal" is descriptive along this arm's own trajectory; it is
not a causal saving relative to either control's selection sequence.
