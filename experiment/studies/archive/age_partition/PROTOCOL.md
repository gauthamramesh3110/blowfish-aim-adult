# Age partition experiment

Confirmed ranges in years: infant 0-1, child 2-12, teenage 13-17, young adult 18-39, middle age 40-64, senior 65+.

Adult ages are 17-90. Infant/child groups are absent. Its existing 15-19 bin is split at 18 in all arms; other five-year age bins are retained. Diabetes retains the 13 BRFSS age codes: young adult codes 1-4, middle age 5-9, senior 10-13. No infant, child or teenage records are available in Diabetes. Empty groups are displayed but excluded from mean group-count error.

Bounded privacy only. Protected record changes replace one coordinate: age may change freely within the same group; all other attributes have complete single-coordinate graphs. Cross-group age changes are not protected. This is weaker than standard bounded DP. No old results are reused.

Arms: standard_dp (direct Gaussian cell measurements, public total only); full_graph (connected full single-coordinate policy, unoptimized graph transform, public total only); partition_graph (same unoptimized graph transform with cross-group age edges removed, exact invariant component totals). The full_graph arm separates the measurement-family effect from the partition-policy effect; full_graph is not relabeled as arbitrary-record-substitution DP.

Every arm uses the same encoded data, two-way plus eligible three-way candidates (<=256 cells), 32 MiB model cap, 10 select/measure rounds, 1000 fit iterations per round and 5000 final iterations. Budget rho=.04: 30% warm start, 10% exponential selection, 60% Gaussian measurement. Raw L1 score sensitivity remains 2. No covariance optimization, tuning, or changed selection criterion.

Age group totals are exactly invariant under partition adjacency and can be disclosed with zero privacy cost. They constrain generation in partition_graph only. For disconnected graphs the positive graph-Laplacian eigenspace represents within-component contrasts. Calibration uses every protected edge, not a sampled maximum. The representation has the same reconstructed graph covariance as the minimum-norm Haney edge transform on the constrained subspace. Component totals are not given to either comparator.

The constrained PGM oracle rescales whole age groups while preserving the current conditional distribution within each group; it is used during every fit, not only to overwrite evaluation outputs. Returned potentials and marginals are reconciled. Toy checks verify edge calibration, reconstruction, zero-sensitivity group totals, and PGM consistency before data runs.

Exploratory block: three paired algorithm seeds 20,21,22, randomized arm order within blocks, both full datasets at one fixed budget. Algorithm seeds are the replication unit. This does not establish equivalence or population generalization. Report seed-level outcomes, paired differences and descriptive 95% t intervals; use a predeclared +/-10% ratio as an interpretive reference only, not evidence from an underpowered test.

Metrics: group-count MAE in records over domain-present groups; group L1 normalized by N; fine-age-bin MAE and normalized L1; mean normalized L1 over age-containing three-way tables; all-three-way mean separately. Evaluate fitted distributions, not sampled records. A synthetic CSV would require stratified generation to preserve exact group totals.

Hypotheses: partition counts are exact up to floating point; individual age counts may improve but are not guaranteed to; age-containing three-way error being close to standard DP is empirical, not a consequence of the policy. Fully protected non-age attributes remain protected under the declared coordinate graph.

Runtime status: JAX import blocked by Windows Application Control. No end-to-end run or JAX-dependent toy test completed. The separate NumPy measurement_check.py is a diagnostic fallback; its outputs are not synthesis results. See RESULT.md.

Runtime resolution: after the user added the project exclusion, JAX loaded. The keyword-only model constructor was corrected before dataset runs. Initial checks and the separate unmeasured-three-way/adjoint validation passed. Both datasets completed all nine planned cases. RESULT.md now contains fitted-model results; earlier blocked status is historical.
