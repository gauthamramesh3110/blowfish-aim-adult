# Age partition graph only: protocol recorded before results

User-requested correction, 2026-10-14. The previous age_partition study explicitly supplied invariant group totals to a constrained fitter. It does not answer this experiment's question and is retained separately for provenance.

Question: what happens when the public age threshold graph is replaced by the approved age partition graph in the existing graph3 pipeline, with no explicit group-total information supplied to generation?

Use the existing experiment.mechanism.optimized_aim.run with optimized=False and three_way=True, exactly as the earlier graph3/standard3 comparison. Do not modify selection, Gaussian measurement, pgm.fit, model inference or upstream mbi. Keep 10 rounds, 1000 iterations per fit, 5000 final, 32 MiB cap, two-way plus three-way <=256 cells, public 30/10/60 budget split. Only the graph factory is temporarily replaced during the policy arm. No covariance optimization. Source hashes and source archives preserve the exact executed implementation.

The existing connected right-inverse graph solver requires one anchor per connected component for disconnected graphs. Extend its original P_G=[incidence, anchors] construction by using one anchor per age group; use the same Q=P_G.T inverse(P_G P_G.T), exact protected-edge sensitivity, cell-noise penalty, and iid Gaussian noise on EVERY coordinate, anchors included. Anchors are a numerical representation, not protected add/remove edges. This preserves all marginal directions rather than dropping unknown group masses. No zero-noise invariant measurements, nullspace restoration from truth, component-count constraints, custom marginal oracle or post-hoc count correction. Fitting uses only noisy observations and public total N. Ground-truth group sums are computed for evaluation only after each mechanism run returns.

Public age groups: infant 0-1, child 2-12, teenage 13-17, young adult 18-39, middle age 40-64, senior 65+. Age edges complete within group and absent across groups. All other attributes use full coordinate substitution graphs. These are bounded policies. This coordinate graph is not arbitrary-record-substitution standard DP; the direct DP arm separately uses sensitivity sqrt(2).

Adult retains the original public five-year encoding except the 15-19 cell is split at 18 so no age cell crosses the approved group boundary. Both arms use this same 17-cell encoding. Diabetes retains its 13 age codes, with young-adult codes1-4, middle5-9, senior10-13. No absent-age data are invented. Empty groups are displayed and excluded from group MAE.

Full datasets, budgets rho=.0025,.01,.04, seeds10-14, two arms (partition graph and matched standard3), totaling 60 new fits. Fresh measurements and fits for both arms; no old numerical results reused. Randomize arm order within seed/budget blocks with public ordering seed20261014. Separate JAX cache per concurrent dataset process. These seeds/settings are chosen for comparability with the earlier threshold confirmation, not fresh confirmatory inference after earlier exploration.

Primary outcomes: partition-count MAE over domain-present groups, fine age-histogram MAE, mean normalized L1 over age-containing three-way marginals. Report all-three-way normalized L1 separately. Evaluate fitted distributions, not sampled synthetic records. Report every seed, paired differences and descriptive 95% t intervals. Seeds are the replicates; marginal tables are correlated outcomes, not additional independent samples. No claim of formal equivalence or universal policy benefit.

Checks before dataset runs: connected graph equals original construction, disconnected P_G full row rank and right-inverse recovery, exact sensitivity over every protected edge, anchor queries equal group counts BEFORE noise but receive nonzero noise, JAX query matches NumPy, original unconstrained fitter does not impose true group totals.

Use experimental-design, statistical-analysis and scientific-visualization procedural skills. Workflow acknowledgement: Kassis et al. (2026), Scientific Agent Skills, arXiv:2609.00065; this credits procedural guidance, not the mechanism or validation.
