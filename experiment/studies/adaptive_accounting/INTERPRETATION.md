# Interpretation and privacy scope

This is an empirical test of accounting under a fixed product policy. A gain
would support the Accounting for Secrets draft's practical motivation; it
would not establish novelty against all privacy-accounting literature or
optimality of this spending rule. A null result would show that nominal
headroom alone is insufficient for this adaptive mechanism and workload.

The policy transform and every measured query have the same sensitivity in
both arms. At the same per-release rho, their noise covariance ratio is exactly
1. The hypothesized gain comes from newly affordable acquisitions or greater
precision, not another graph-based discount on cell queries. Thus three-way
cell error is a relevant primary outcome here even though earlier policy-versus-
standard-DP measurement discounts mainly benefited ranges.

The attribute guarantee covers a single field substitution along a policy edge.
A whole-record replacement can require several edges, so this is not a claim
of the same privacy guarantee as whole-record DP. Public benchmark seeds,
truth-based evaluations and reference reruns are reproducibility devices;
a confidential deployment must not publish its noise seed or treat repeated
runs and raw-data evaluation as free private operations.

The exact ledger verifies pathwise affordability. To justify the theorem for
this adaptive mechanism, fix a protected attribute edge and condition on each
past released transcript. SELECT has its declared zCDP cost; a measurement
outside that attribute has zero conditional cost; one containing it has at
most its declared Gaussian cost. Costs and eligibility depend only on that
past transcript and public metadata. The filter caps every path's total for
this edge. A formal proof must apply adaptive conditional composition with
that predictable cap, including stopping. Selection costs never fall below
the initial positive cost (terminal stops immediately), giving a finite
public upper bound of 160*d+1 rounds. Numerical implementations additionally
check the actual float calibration against exact rational costs.

Optimization control matches total iterations, not convergence or runtime.
Accuracy concerns the fitted distribution, not finite sampled synthetic rows.
Primary uncertainty is across 20 prespecified paired seeds; the single pilot
has no confidence interval, significance claim, or estimated generalization.

Twenty confirmation seeds are a prespecified compute allocation, not a power
calculation justified by the single pilot. Their interval describes mechanism
randomness on this fixed dataset; it does not estimate population or cross-
dataset uncertainty. Interpret a null result through its interval, rather
than as proof that accounting cannot help.
