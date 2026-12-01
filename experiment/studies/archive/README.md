# Archived exploratory studies

These studies ran between October and November 2026. Each one tried to make
Blowfish AIM beat standard-DP AIM on mean three-way **cell** error. None
succeeded. Range-query error improved consistently, and three-way cell error
was unchanged or worse.

They were archived on 2026-11-24 because the objective was mismatched with the
policy. A threshold policy discounts smooth queries over an ordered attribute,
such as wide ranges. A single cell gets no discount. Under the reconstructed
policy noise, a linear query's variance is proportional to its graph Dirichlet
energy, `Σ_edges (q_u − q_v)²`. A cell indicator has high energy, while a wide
range has energy only at its two ends. The active follow-up is
[`../workload_frontier/`](../workload_frontier/PROTOCOL.md).

Imports and paths were rewritten from `experiment.studies.<name>` to
`experiment.studies.archive.<name>`. Saved results, logs, and recorded source
hashes are unchanged, so a recorded source path may still name the
pre-archive location.

| Study | Question |
|---|---|
| [age_partition](age_partition/RESULT.md) | Disconnected age-group policy with exact group totals |
| [age_partition_graph_only](age_partition_graph_only/RESULT.md) | Same policy through the ordinary graph pipeline |
| [age_threshold_graph_only](age_threshold_graph_only/RESULT.md) | Age θ=1 threshold policy, measure step only |
| [age_threshold_select_transform](age_threshold_select_transform/RESULT.md) | Transformed residuals in SELECT |
| [age_threshold_budget_match](age_threshold_budget_match/README.md) | Accuracy-matched measurement prices |
| [age_adaptive_aim](age_adaptive_aim/README.md) | Adaptive AIM schedule, θ=1 |
| [age_adaptive_sensitivity_discount](age_adaptive_sensitivity_discount/README.md) | Banked sensitivity discount |
| [age_adaptive_transformed_workload](age_adaptive_transformed_workload/README.md) | Transformed selection with a common workload, θ=1 |
| [age_adaptive_transformed_theta4](age_adaptive_transformed_theta4/README.md) | The same at θ=4 |
| [age_adaptive_theta4_replay](age_adaptive_theta4_replay/README.md) | Replay of standard-DP schedules |
| [age_adaptive_graph_queries](age_adaptive_graph_queries/README.md) | Graph-derived weighted counts, ratio and additive scores |
| [strategy_optimization](strategy_optimization/README.md) | Public covariance-optimized measurement strategies |
