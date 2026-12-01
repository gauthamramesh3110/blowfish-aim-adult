# Adult θ=4 with standard-DP AIM's exact selection schedule

Reuse the 15 saved standard-DP schedules from the
[adaptive θ=4 experiment](../age_adaptive_transformed_theta4/README.md).
For every budget (0.0025, 0.01, and 0.04) and seed (10–14), replay the
same warm-start and adaptive marginals in order. The two replay arms
use the original Private-PGM iteration counts and fit after each round.
They share the same Gaussian draws before scaling within each pair.

- **Standard DP:** reuse the saved baseline results.
- **Equal budget:** measure each scheduled marginal with its baseline
  measurement budget.
- **Proportional budget:** charge the earlier sensitivity-based cost on
  age-containing measurements before the final round. Reinvest their savings
  in the last scheduled measurement. All arms share the same total
  measurement allowance along a matched schedule.

Both replay arms use the θ=4 graph query for age-containing marginals
and ordinary counts with √2 sensitivity for other marginals.
Score every fitted model on the prior common modified three-way workload
and retain ordinary cell L1 for context. The plots show only the five-seed
means. Paired intervals are descriptive and unadjusted.

This is a controlled replay on the public Adult benchmark. The shared
selection costs in the reference schedule define a comparison allowance.
The reused schedule depends on earlier data accesses, including the standard-DP
pilot measurements that fed selection and annealing. A private-data deployment
would need to account for generating that schedule as well as the new releases.
The reference ρ labels do not state the privacy guarantee of such a deployment.

Run from the repository root. Completed cases are checkpointed and verified
against the reference schedule and source hashes before resuming.

```powershell
.venv/Scripts/python.exe -B -m experiment.studies.archive.age_adaptive_theta4_replay.run
```
