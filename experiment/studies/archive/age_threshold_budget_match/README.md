# Adult age threshold with accuracy-matched measurement budgets

This study uses Adult, a public total, and the existing bounded policy with
theta = 1 on encoded age bins. Other coordinate graphs are complete. It uses
the three budgets, five seeds, candidate set, and fitting settings from the
age-only threshold study. The two saved controls are verified against source,
dataset, settings, encodings, and package versions.

For each marginal, the benchmark is expected mean absolute error over its
original cells after unbiased Gaussian reconstruction with the public total.
For policy measurements, the ungrounded graph Laplacian determines the
reconstructed covariance. For direct DP, the projection onto the known total
determines it. The budget fraction is the squared ratio of expected errors.
Use the direct DP strategy at the reference budget when the graph cannot
match cell MAE at a discount. These prices use public graph information.

The first ten rounds use the existing SELECT budget and score structure, with
the noise penalty evaluated at each candidate's measurement budget. The
remaining budget must pay for SELECT and an affordable measurement to run
round eleven. Record the ledger and fitted metrics at round ten, and at
round eleven when the balance permits it. The match applies to the pre-fit
linear estimator. Fitted histogram, range, and three-way errors are evaluated
separately.

From the repository root, use a dedicated BLOWFISH_JAX_CACHE path.

```powershell
.venv/Scripts/python.exe -B -m experiment.studies.archive.age_threshold_budget_match.run --check
.venv/Scripts/python.exe -B -m experiment.studies.archive.age_threshold_budget_match.run
```

The public audit bounds savings over any eligible selection schedule. The
full runner resumes from results/adult.json when its metadata matches.
