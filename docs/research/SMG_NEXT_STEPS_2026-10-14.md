# Candidate Blowfish questions for select-measure-generate

Scoping date: 2026-10-14. This is a short narrative novelty check and proposal, not a systematic review or a claim that the proposed questions are unpublished. No new mechanism or experimental result is established here.

## Current evidence and implementation

The age-only partition and theta=1 studies improve policy-aligned counts/ranges and sometimes fine age histograms, while age-containing three-way average error shows no consistent improvement. This does not establish that the conditional correlations are unchanged or that SELECT or GENERATE caused the gap. Error decomposition and controlled experiments are needed.

The active optimized_aim.py implementation already subtracts a policy-dependent expected reconstructed-cell-noise penalty from each candidate's raw L1 discrepancy. Therefore a generic instruction to make selection aware of noise is insufficient as a new contribution. Raw discrepancy score sensitivity remains2 in the bounded runs. The fitter already uses the actual transformed measurement operator; simply fitting in the correct release space is also not a new proposed fix.

## Recommended main question

Can an age-only privacy relaxation be converted into better accuracy for protected joint relationships, and what changes to SELECT and GENERATE are necessary for that transfer?

Example target: age x sex x income, separating age mass from the sex/income joint distribution within each age bin. Preserve protection on every non-age coordinate; distinguish joint cell error from conditional distribution error and use fixed/public weighting so changing age mass does not change the evaluation target.

First diagnostic: controlled synthetic datasets with the same age histogram but independently varied age-associated correlations and genuine three-way interactions. Use a small domain where full joint inference is tractable. A public fixed measurement schedule separates measurement geometry from adaptive selection; fitting the same noisy observations with different model families separates information availability from model limitations. Any mechanism using private data for a new selection score needs its own valid sensitivity/privacy accounting. Offline oracle diagnostics are not deployable private algorithms.

Potential mechanism contribution: rank candidate measurements using the policy's noise directions and their expected reduction of the target joint workload's error, beyond the current scalar cell-error/noise score. Keep the graph fixed and test a matched DP/full-age-graph counterpart with the same proposed selector so generic selection improvements are not attributed to Blowfish. Preserve the same measured-query family and model capacity when isolating SELECT. A useful negative result would need a nontrivial bound or counterexample identifying when transfer is impossible under stated assumptions, beyond established histogram/query lower bounds.

Other directions: (1) policy-dependent information allocation: can cheap age measurements release budget for protected interactions at a fixed mixed-workload accuracy target? A generic budget sweep is insufficient; seek a principled rule and controlled policy-specific advantage. (2) graph-aware query-error certification for adaptive synthesis: predict which joint/range queries remain unreliable from the noisy release and graph structure, then use that information for selection or stopping. AIM already has query-error bounds, so extending a bound mechanically is insufficient; investigate correlated transformed measurements and inference/model bias explicitly.

## Primary sources and novelty boundaries

- Haney, Machanavajjhala and Ding, Design of Policy-Aware Differentially Private Algorithms: https://arxiv.org/html/1404.3722 . Reviewed transformation scope and Section6 empirical data-dependent behavior. The paper already studies data-dependent algorithms and failures of automatic improvement, as well as disconnected policies. Neither a generic adaptive-transformation theorem nor exact disconnected-component counts should be presented as an unexplored question.
- McKenna et al., AIM: https://www.vldb.org/pvldb/vol15/p2599-mckenna.pdf . Reviewed selection score, workload weights, adaptive budgeting and uncertainty sections. Expected utility, workload-aware selection and adaptive budgets are established ingredients.
- ResidualPlanner+: https://link.springer.com/article/10.1007/s00778-026-00981-9 and https://arxiv.org/abs/2305.08175 . Reviewed linear Gaussian strategy/covariance optimization and reconstruction descriptions. Noise covariance and residual measurement optimization are established neighboring work; this does not establish a Blowfish-specific adaptive-synthesis result.
- A 2025 paper titled Partition-based differentially private synthetic data generation was discovered at https://www.sciencedirect.com/science/article/abs/pii/S0020025525008084 . Only the indexed abstract was available; full text retrieval failed. It describes marginal partitioning and cost-effective selection/budget allocation. Do not assume these general design ideas are novel without obtaining the paper. Computational partitioning in standard DP is distinct from a disconnected Blowfish privacy graph.

The strongest prospective contribution would connect a policy-specific design principle to a provable property or controlled, generalizable joint-utility gain and evaluate it in more than one select-measure-generate instantiation. Current evidence does not prove such a contribution exists.

## Search log

Web searches on 2026-10-14 (ranked discovery, incomplete coverage; encryption and footwear meanings caused irrelevant results):

1. Blowfish privacy adaptive query selection synthetic data AIM policy aware select measure generate
2. differential privacy adaptive query selection covariance workload AIM residual planner policy
3. Haney Machanavajjhala Ding Design Policy Aware Differentially Private Algorithms transformation data dependent
4. "Blowfish" "synthetic" "selection"
5. "Blowfish" "AIM" privacy
6. "Blowfish" "exponential mechanism"
7. "policy-aware" "select-measure-generate"
8. "Blowfish privacy" "synthetic data" -encryption -cipher -Malibu
9. "policy-aware" "synthetic data" "privacy" -encryption
10. "differential privacy" adaptive query selection anisotropic noise covariance synthetic data

Procedural guidance: literature-review and scientific-critical-thinking skills, Scientific Agent Skills. These notes are preliminary research proposals and should not be cited as experimental findings.
