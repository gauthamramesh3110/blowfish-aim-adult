# Adult adaptive AIM with transformed selection and a common evaluation workload

This exploratory comparison uses Adult, the existing 17-bin age encoding,
bounded substitution, public row count, age θ = 1, total ρ = 0.01, and algorithm
seeds 10, 11, and 12. The existing adaptive schedule, model guard, eligible
marginal sizes, workload weights, and Private-PGM fit settings apply.

| Arm | Query on age-containing candidates | Measurement budget |
|---|---|---|
| Standard DP | Direct cell counts | Nominal adaptive budget |
| Transform, equal allocation | Edges of the existing Blowfish query | Nominal adaptive budget |
| Transform, proportional allocation | Same edges | Nominal budget times squared sensitivity divided by 2 |

All age-free candidates use direct cell counts and L2 sensitivity √2.
Prepare query operators and sensitivity bounds before selecting. Each candidate
uses the same query for selection, release and fitting, omitting the known total
coordinate of the transformed queries. For selection, multiply transformed L1
discrepancy and its expected Gaussian noise penalty by the original cell count
divided by the number of query coordinates. This preserves direct AIM's score
scale and avoids rewarding a candidate simply because it has more coordinates.
Calibrate the exponential mechanism using the largest weighted and scaled L1
bound over feasible candidates. Annealing uses discrepancy in query coordinates,
and the measure step separately uses the chosen query's L2 bound.

The proportional arm targets standard DP's nominal per-coordinate variance
before the terminal round. This shares a noise *scale* across coordinates
representing different statistics. Unspent budget remains available for future
rounds. The terminal round uses the same 10/90 split of the actual remaining
budget across all arms. The DP arm protects arbitrary full-record substitutions.
The transformed arms use the existing Cartesian Blowfish policy.

All models are scored on the same 364 queries at the table level. Each
age-containing three-way table contributes the mean absolute error of its full
graph edge coordinates. Each age-free table contributes the mean absolute
error across its cells. Divide each by the public row count and average tables
equally. Report all tables, the 78 age-containing tables and the 286 age-free
tables separately. Report original normalized cell L1 for context.

The evaluation computes the same edge operator via the one-axis Laplacian
eigenbases, avoiding the dense inverse limit for large evaluation tables.
Run checks and cases from the repository root. Use a separate
`BLOWFISH_JAX_CACHE` for each concurrent worker. Existing results remain in
their original study directories.

```powershell
.venv/Scripts/python.exe -B -m experiment.studies.archive.age_adaptive_transformed_workload.run --check
.venv/Scripts/python.exe -B -m experiment.studies.archive.age_adaptive_transformed_workload.run --seed 10
.venv/Scripts/python.exe -B -m experiment.studies.archive.age_adaptive_transformed_workload.analyze
```
