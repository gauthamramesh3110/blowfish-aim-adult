# Adult adaptive AIM at age threshold θ = 4

This repeats the [θ=1 study](../age_adaptive_transformed_workload/README.md)
with θ=4 encoded age bins, ρ = 0.0025, 0.01 and 0.04, and five matched
algorithm seeds (10–14) at each budget. All 45 cases are newly fit because
the older results did not save fitted model projections for rescoring.

The three arms are standard DP, transformation with nominal equal measurement
budgets, and transformation with proportional measurement budgets. Age-free
measurements keep the direct counts and √2 sensitivity. The transformed arms
use the same age-containing edge query for selection, Gaussian measurement,
and fitting. The graph includes all age edges spanning up to four bins.
Calibrate transformed selection with its L1 sensitivity over those edges and
all complete-axis edge types, and the release with its L2 sensitivity.

The modified three-way score applies the same θ=4 operator to all arms,
including standard DP. It transforms the age-containing tables and uses direct
cells for age-free tables. It averages normalized coordinate MAE equally across
tables. An age-containing score computed with the θ=1 graph answers a different
set of queries; for a direct cross-policy comparison, score the fitted models
on one fixed evaluation workload. The original cell L1 is also retained.

The plot contains one mean per arm and ρ, with all-table, age and non-age panels.
The result tables retain the seed-level metrics and paired intervals. The
intervals describe variation across seeds on the same Adult data, without
a multiplicity adjustment.

From the repository root:

```powershell
.venv/Scripts/python.exe -B -m experiment.studies.archive.age_adaptive_transformed_theta4.run
```

The runner validates the operators, checkpoints each completed case under
`results/`, and produces the figures in `analysis/` when all cases finish.
To resume with less memory, run the same command with `--workers 1`.
