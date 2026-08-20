# Conclusion

> **Experimental branch note:** These conclusions use the existing 100-run
> sweep, which predates the dense solver. The new backend matched the four-arm
> check, but the full sweep has not yet been regenerated on this branch.

This experiment asked whether adding a Blowfish policy to AIM improves the
queries targeted by that policy at the same privacy budget.

The answer is **yes for some queries, but not overall**.

- Policy-aware AIM improved many wide range queries.
- The improvement was strongest under bounded DP.
- General three-way marginal accuracy was about 5% worse under bounded DP and
  15% worse under unbounded DP on average.
- At the largest budget, bounded policy and bounded standard-DP AIM were tied on
  general error, while the widest age-query error fell from 113.4 to 32.0
  records.

The result is best described as a trade-off:

> The policy moves accuracy toward the questions it was designed to answer.

It should not be presented as evidence that Blowfish is always more accurate or
more private. A Blowfish policy deliberately changes which distinctions receive
direct protection, so the policy itself must be justified.

## What can be claimed

For this Adult dataset, this policy, these budgets, and this implementation,
the graph-based measurement improves many wide interval counts under bounded
DP while causing a small loss in general marginal accuracy.

## What cannot be claimed

- The result has not been tested on other datasets.
- Downstream tasks such as classification were not evaluated.
- The experiment scores a fitted probabilistic model, not an exported
  synthetic CSV.
- Five seeds are enough for a small experiment, but not for a broad statistical
  claim.
- The experiment does not prove that the selected policy is the best or safest
  policy for Adult.

## A sensible next step

Keep the current experiment as the baseline. If the project needs one extension,
apply the Blowfish transform only to marginals containing an ordered attribute.
The current results show that these are where the range-query benefit occurs,
while policy transforms on purely categorical marginals add complexity without
helping the evaluated range queries.

The supporting measurements are in the primary study's
[`RESULTS.md`](../experiment/studies/policy_comparison/RESULTS.md).
