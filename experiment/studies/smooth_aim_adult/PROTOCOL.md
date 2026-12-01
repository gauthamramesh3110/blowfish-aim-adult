# Full Adult AIM smoothing experiment

Protocol fixed 2026-11-30 before the first integrated fit. This follows the
synthetic 1-D screen in ../smooth_reconstruction/RESULT.md. It is an exploratory
end-to-end mechanism experiment, not a claim of novelty or a new privacy theorem.

## Question and controls
Do smooth age measurements improve full-table AIM synthesis of Adult beyond
Haney AIM with the same public age-smoothness preference?

Use all 32,561 rows and all 14 encoded attributes in the repository Adult CSV,
with existing public bins. Age has 16 five-year bins [15,95). Policy: bounded
product neighbours; age threshold 1 bin, every other attribute a complete graph.
Thus theta=1 means neighbouring age bins, not one year. The public total is fixed.
No attribute is removed from modeling or evaluation.

Four arms:
1. haney: existing adaptive Haney AIM, no added curvature prior.
2. haney_curvature: Haney measurements with a public age curvature prior.
3. smooth3_curvature: replace every age-containing measurement by convolution
   [.25,.5,.25] along age and identity on other axes; keep Haney elsewhere.
4. smooth5_curvature: the same with [.0625,.25,.375,.25,.0625].
All three curvature arms use exactly the same prior construction, fitting
objective, raw-cell selection score, privacy accounting, and model guard.

## Public curvature preference
For each distinct measured clique containing age, add one zero-valued public
pseudo-observation of the second differences along its age axis. It does not
read the data. Its standard deviation tau is determined by 24 publicly generated
smooth age distributions (same generator/seed as the previous pilot), scaled to
public N / the number of other cells in the clique:

    tau = max(1, sqrt(mean over fixtures and age positions of (D2 expected_counts)^2))

Fit sum ||A x - y||^2 / sigma^2 + ||D2_age x||^2 / tau^2 using Private-PGM,
with nonnegative marginals and the same public total. Each prior occurs once
per distinct measured clique, irrespective of repeat measurements. There is no
private tuning, test-data kernel selection, or uncharged truth-derived prior.
This is a fixed Gaussian curvature preference, not the same as per-target
optimal tuning or an assumption that real Adult is known to be smooth.

## Selection, noise prediction and privacy
- Keep original adaptive AIM schedule: 90% measurement share, initial horizon
  16 x 14, 1,000 fit iterations, 5,000 final iterations, 32 MiB guard, all one/two
  way candidates plus three-way candidates of <=256 cells.
- Smooth queries are publicly padded at the age boundaries. Construct the exact
  product operator and enumerate protected product-graph column differences for
  L2 sensitivity. Never infer joint sensitivity from the age-only calculation;
  changing a categorical attribute can be the maximum.
- Gaussian sigma = sensitivity / sqrt(2 rho_measure). Sum every measurement and
  exponential-selection cost in the same scalar ledger; consume the full budget.
  Public regularizers are postprocessing and consume no additional budget.
- Selection uses original unsmoothed cell L1 residual and occurrence weights.
  Its exponential-mechanism sensitivity stays 2 x maximum occurrence weight.
- For age-containing regularized candidates, predict cell-noise L1 from the
  covariance of their local linear reconstruction with the same known total
  and public curvature penalty. This is a public noise surrogate; it does not
  include unknown reconstruction bias or full PGM constraints. Apply the same
  surrogate to annealing in all three curvature arms. Other cliques retain the
  established Haney penalty. The vanilla haney control runs unchanged.
- Store noise-surrogate checks and per-clique public sensitivity predictions
  before the first integrated fit. Predictions are not final-utility claims.

## Fixed full grid
Four arms x rho in {.01,.0025,.04} x seeds 10..14 = 60 complete Adult fits.
Start with rho=.01, seed 10 pilots; those cases count toward the full grid if
checks pass and source hashes remain identical. Every worker owns its JAX cache
and CPU core allocation. Save each completed case atomically and resume only
when source/configuration/data hashes match.

## Outcomes and analysis
Primary setting: rho=.01. Primary contrast: smooth5_curvature versus
haney_curvature. Also compare vanilla haney to avoid a weakened baseline.
- Mean normalized L1 error of all 364 three-way tables (general utility).
- Age range RMSE over all 136 contiguous age intervals (target utility).
Secondary: age cell RMSE, mean normalized L1 of the 78 age-containing three-way
marginals, age range MAE by interval width, fit residuals, rounds, selection and
measurement budgets, convergence, runtime and peak memory.
Evaluate fitted models as primary, keeping sampling error separate. Generate
one full-size encoded synthetic table per completed model, using a separate
public sampling seed; evaluate its cell and age-range errors separately.

Pair comparisons by seed. Report ratio of means and paired differences with
95% t intervals over the five independent seeds. Primary two-sided tests for
width-5 versus each Haney baseline on each of the two primary outcomes form a
family of four; apply Holm correction. Other comparisons/ratios are exploratory.
The 364 tables are not 364 independent experimental replicates. Low power with
five seeds and one dataset limits generalization.

A useful target is at least 10% lower age-range error with no more than 5%
higher general cell error versus both Haney baselines. This is an effect-size
guide, not an equivalence claim. Report negative results in full. Do not change
prior strength, score, kernels, policy, or bins after seeing outcomes.

## Verification and deviations
Before full fits: exact sensitivity for age and age/category moves; query and
adjoint agreement with NumPy; padded mass preservation; curvature operator and
prior independence from truth; linear noise covariance versus Monte Carlo;
known-total feasibility; existing adaptive schedule at no-prior; tiny-domain
PGM fits; full Adult pilot budget/finite-output checks. Any necessary numerical
or implementation correction after fitting starts is recorded here and affected
cases are rerun. No outcome-driven design changes.

## Authoring resource
Experimental-design, statistical-analysis and scientific-critical-thinking
skills: Kassis, T., Agarwal, V., He, Y., Patel, D., and Brueckner, A. M. (2026),
Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents,
https://doi.org/10.48550/arXiv.2609.00065. This is authoring guidance, not evidence
for the mechanism's utility.
