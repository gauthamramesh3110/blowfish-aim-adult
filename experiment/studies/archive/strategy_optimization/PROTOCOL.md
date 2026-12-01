# Public measurement-strategy optimization protocol

Recorded before new-arm results, 2026-10-12 (Toronto).

## Question and scope

Can public Gaussian strategy optimization under the existing Blowfish policy
reduce fitted-model three-way error while preserving ordered interval accuracy?
Adult and Diabetes use existing fixed-width encoding, all records, unchanged
threshold/full Cartesian graphs. Root dataset files have identical SHA-256 to
existing study copies. Bounded is primary; unbounded is supplementary. The
unbounded standard reference protects add/remove, whereas policy arms also
protect graph substitutions: these are different guarantees.

## Public optimization and privacy

For marginal graph Laplacian K, search C(t)=(1-t)K/mean(eigenvalues)+tI on the
nonconstant subspace for bounded adjacency. Unbounded uses K+I, retaining the
constant. Grid t=0,.025,.05,.1,.2,.4,.6,.8,1. Measure A=C(t)^(-1/2), with noise
Delta(A)/sqrt(2*rho_measure). Delta is the maximum actual column difference
over all graph edges; unbounded also includes every column norm. This directly
proves Gaussian zCDP calibration under the fixed policy.

Public objective: .85 mean cell SD + .15 mean interval SD, equal weighting of
attribute/width strata. Each stratum's expected absolute noise can increase
at most 10% relative to t=0. This is a per-release surrogate guard; eventual
PGM ranges can worsen. t=1 is isotropic, t=0 graph covariance. This is finite
family optimization, not global optimality or exact optimization of final
synthetic three-way loss. Two-way cell accuracy is a proxy; eligible three-way
releases directly target workload tables. No counts enter strategy optimization.

One-way warm start retains original graph measurements. Ten rounds, 1000
iterations per round, 5000 final; budget 10% warm /45% select /45% measure.
SELECT retains raw L1 discrepancy, sensitivity 2, and correct public reconstructed
cell-noise penalty. Candidates: all two-ways, optionally three-ways <=256 cells.
A 32 MiB junction-tree parameter bound applies equally to controlled variants.

## Arms, development, confirmation

- standard/policy: unchanged original AIM, contextual references.
- graph2/optimized2: same two-way pipeline, graph versus optimized releases.
- graph3/optimized3: same two/three-way candidates, graph versus optimized.

Development seeds 0,1 at rho .0025,.04. Begin a smoke seed at .04 to measure
cost. Confirmation seeds 10-14 (fresh) at rho .0025,.01,.04, both datasets.
Freeze the chosen optimized arm after development and before confirmation.
Include its controlled graph counterpart and original policy/standard references
where computationally feasible. Record resource amendments before affected runs.
Benchmark-dependent method selection is exploratory and not privacy-free tuning
for a deployment; deploy with public choices or account for private tuning.

## Outcomes and analysis

Primary: mean normalized L1 over ALL three-way tables (364 Adult,1540 Diabetes),
sum(abs(model-truth))/n. Also bounded TV=L1/2, median/p90/worst table L1 and
ordered-containing versus categorical-only strata. Range: all contiguous
intervals, MAE records and MAE/n by ordered attribute and width 1-2,3-5,6-10,
11-20,>20. Report worst ratio and fraction within 10% of original graph;
do not infer preservation from a pooled average. Also runtime, unique selected
cliques, three-way selections, model size, mixtures, fitting residuals, ledger.

Seed is replicate, paired within dataset/budget. Tables/cells are dependent
outcomes. Show all seed dots and paired mean differences with descriptive 95%
t intervals; n=5 has limited precision. No thresholded significance claims.
Do not retune on confirmation. Graphs: workload versus budget, paired changes,
range ratio matrices, tradeoff, strategy diagnostics. PNG300dpi/SVG/PDF, captions,
underlying data, rendered inspection; preserve neutral and negative outcomes.
Original sweeps remain intact. Fitted models are primary; no sampled CSV claim.

## Sources and acknowledgement

[Matrix mechanism](https://people.cs.umass.edu/~miklau/assets/pubs/dp/Li15matrix.pdf),
[ResidualPlanner](https://arxiv.org/abs/2305.08175v1),
[Haney et al.](https://arxiv.org/html/1404.3722).
The finite family and guard here are a proposed adaptation, not proven synthesis
improvements from those papers.

Methods assistance: Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner,
A. M. (2026), [Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065).

## Execution amendment before development

The first eager-projection Adult graph3 smoke completed in 566 seconds; the
Diabetes eager smoke was stopped before completion. Its partial document and
the completed Adult record are preserved. To make the full study feasible,
all development/confirmation arms use exact NumPy log-space variable elimination
for repeated model projections. On a four-attribute nontrivial chain model,
every one-, two-, and three-way projection and reversed-axis query matched the
eager JAX reference: maximum absolute discrepancy 4.27e-14. No fitting iterations,
privacy settings, or query definitions were changed. The existing default AIM
still uses the original projection; the faster path is explicitly opt-in.

## Matched standard-DP information control

Added before confirmation: standard3 uses the same eligible three-way candidates,
budget split, and junction-tree size limit as graph3/optimized3, with direct
standard-DP counts in both warm start and rounds. This prevents attributing the
benefit of richer measurements to Blowfish or covariance optimization. Existing
development runs retain their source snapshot in development-source-v1.zip;
the standard3 extension changes no existing-arm behavior. Its separate result
document is explicitly joined by phase, dataset, rho, and seed.

## Additional exploratory residual strategy, before its results

Because the initial finite covariance family adds little on Diabetes, add a
development-only residual3 arm before choosing confirmation arms. Remove the
constant and one-way subspace from each two-/three-way release and optimize
the same covariance family on the remaining interaction subspace. The original
private one-way warm start and row-count release already span the removed
directions. Together, one-way tables and the full interaction subspace span the
selected marginal; this does not discard its higher-order dependencies. Every
protected edge is explicitly recalibrated in the reduced operator. SELECT
remains the same raw marginal L1 score, so its sensitivity/accounting is unchanged.
This is an exploratory decomposition-plus-optimization change, distinct from
the optimized3-vs-graph3 isolated covariance comparison. One-way range directions
have zero noise from the residual release, but final model ranges may worsen
because noisy warm-start information can receive less redundant refinement.

## Second exact-projection execution refinement

Before confirmation, factor independent connected components of the released
model and cache their smaller query projections. This is an exact independence
factorization of the model, not data preprocessing or an approximation. Connected
and disconnected toy models, all one/two/three-way and reversed-axis projections,
matched eager JAX within 5.69e-14 absolute error. Completed development results
are retained; remaining Diabetes main cases are recorded in a separate document
with fresh source hashes/snapshot, skipping already completed seed/arm cases.
This changes execution only. Duplicate seed records are rejected by analysis.

## Exact model-size execution refinement

The main remaining bottleneck was reconstructing a junction tree for every
candidate. Replace this calculation with integer-mask greedy elimination and
maximal elimination bags. The variable ordering and bag-size sum agree exactly
with mbi's hypothetical_model_size in 300 randomized cases (4,14,22 attributes).
No candidates, limits, or fitting settings changed. Unfinished Diabetes
development cases are combined into fast-development.json, skipping ALL completed
cases across its earlier documents. Those documents remain intact. Every new
result document archives its source and lock alongside its code fingerprints.

## Public precision-allocation exploration before its results

Development indicates the three-way information benefit is strong, but Diabetes
final ranges worsen. Add allocation-development with a PUBLIC fixed split of
30% warm /10% select /60% measure for graph3, optimized3, and standard3. This
allocates more Gaussian precision to BOTH univariate ranges and interaction
tables by reducing the original 45% SELECT allocation. Policies, total rho,
rounds, data, model cap, and fitting iterations stay fixed. Use seeds 0,1 at
rho .0025,.04, the same exploratory blocks. Original policy/standard references
remain at their original 10/45/45 split and may be reused from matching completed
development records with explicit source-document provenance. Covariance-only
contrasts are still optimized3 versus graph3 WITHIN the new shared allocation.
Any comparison with the original policy is a combined change (candidate set,
allocation, and strategy), not evidence for covariance optimization alone.
Hyperparameters are fixed before fresh-seed confirmation; no private-data
tuning claim is made for this public-benchmark exploration.

Benchmark reproduction with both execution refinements selected the identical
ten Adult graph3 cliques; mean L1 differed by 6.86e-8. This is mathematical
equivalence with floating-point fitting variation, not a promise of bitwise
reproducibility. An initially overstrict 1e-8 pipeline tolerance was exceeded;
the explicit accepted check uses 1e-6 absolute normalized L1 and .05 records
range MAE tolerance, and records the actual discrepancies in
benchmark-reproduction-check.json. Toy marginal checks remain within 5.69e-14.

## Analysis correction before confirmation

Keep every interval in the raw range MAE tables. In bounded runs, omit any
width stratum consisting solely of the full-domain interval from range ratios
and preservation fractions: this query is exactly the public total, and its
approximately 1e-10 record error is floating-point roundoff. In Diabetes this
is Education / width 6-10. Annotate it as `total` in heatmaps. Report all
remaining strata and paired absolute MAE differences as well as ratios.

Privacy scope: the proof conditions on the fixed public encoded domain/policy
and bounded total. The unchanged CSV loader factorizes observed categorical
values. These benchmark schemas are treated as public; the loader does not
provide private category discovery for deployment. Fitting and evaluation here
do not establish privacy for a data-dependent domain-discovery stage.

## Frozen confirmation, before fresh seeds

All development cases are complete and audited. Choose graph3 at 30/10/60 as
the primary candidate: development marginal gains hold on both datasets;
allocation improves Adult utility/ranges and several Diabetes range strata.
Covariance-only effects are small or inconsistent, so retain optimized3 as an
isolated comparison rather than presume an advantage. Retain original policy
and matched standard3. Confirm seeds 10-14 at rho .0025,.01,.04 on both datasets
(120 fresh runs), with source hashes/settings recorded in freeze.json before
execution. No tuning based on confirmation. Seed chunks may run concurrently
with distinct paths/caches. Range regressions will be reported even if they
make the primary candidate unsuitable for a strict preservation requirement.

## Attribution clarification during analysis (no mechanism changes)

The optimized-vs-graph comparison controls candidate coverage, allocation,
fitting, and model cap, but also changes the representation: optimized bounded
strategies omit the redundant public-total direction and use its reconstructed
cell-noise penalty, while graph controls keep the original anchored graph
representation/penalty. Its final constrained graph covariance is equivalent
to t=0, but the selector's public penalty has a small anchor contribution in
the original control. Describe this as a controlled strategy-adaptation
comparison, not a pure mixture-only ablation. A strict covariance-only causal
claim would require a t=0 eigenbasis/penalty-matched control. Confirmation
settings/source remain frozen; only interpretation and figure captions change.

## Supplementary range-priority exploration, before its outcomes

The frozen confirmation shows all Adult graph3 range strata within 10%, but
several Diabetes strata regress. Keep the primary freeze/results unchanged.
Explore Diabetes graph3 at a PUBLIC 70% warm /10% select /20% measure split,
seeds 0,1 and rho .0025,.04, as range-priority-development. Reuse explicitly
marked original-policy development references. This is a new exploratory
allocation motivated by the confirmation tradeoff, not a retuned primary
confirmation. Model cap, candidates, iterations, policy and source stay fixed.
Compare against the existing 30/10/60 development arm using matched seeds.
If the tradeoff is useful, freeze it before fresh-seed supplementary validation;
otherwise retain its negative outcome. Do not present development as confirmation.

Supplement closure: all four new Diabetes cases complete. The 70/10/20 split
slightly worsens three-way L1 and geometric-mean range ratio at both budgets;
the fraction of strata within 10% also declines. Its modest worst-ratio decrease
does not provide a useful overall tradeoff. Retain this exploratory result;
do not initiate supplementary confirmation or retune the primary candidate.
