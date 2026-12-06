# Adult pilot figures

One paired seed (9000), rho=.01, full Adult. These are descriptive figures;
there are no confidence intervals or accuracy-versus-round observations.

- privacy_spending: summed release cost and maximum attribute exposure versus
  adaptive round. Round 0 is after all one-way warm measurements. Scalar ends
  at round25; attribute accounting ends at round32. Lines do not extend beyond
  observed endpoints. Summed cost is diagnostic in the attribute arm.
- round_budgets: actual measurement and SELECT costs in each adaptive round.
  These are operation costs, not an error curve or a common Gaussian stddev.
- final_accuracy: separate endpoint observations, unconnected across unordered
  methods. Extra-fitting scalar reuses its old noisy measurements.

CSV files contain every plotted numeric observation, with per-attribute
exposures also included in spending.csv. No smoothing, interpolation model,
seed averaging, exclusions or new private-data access was used. Colors are
supplemented by distinct markers and line styles. All figures are general
research drafts; no journal-specific compliance is claimed.

Reproduce from repository root:
`.venv/Scripts/python.exe -B -m experiment.diagnostics.adaptive_accounting_figures`
Use --force only to explicitly replace outputs. Plotting lives outside the
frozen study's source globs, so it does not invalidate its source fingerprint.
Scientific-visualization skill used (Kassis et al., Scientific Agent Skills,
2026, https://doi.org/10.48550/arXiv.2609.00065).
