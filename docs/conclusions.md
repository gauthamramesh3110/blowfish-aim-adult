# Conclusion

> **Adult provenance note:** The Adult values use the existing 100-run sweep,
> which predates the dense solver. The backend matched its four-arm check, but
> that full Adult sweep has not been regenerated. The Diabetes values come from
> a new 100-run sweep using the current dense solver.

This experiment asked whether adding a Blowfish policy to AIM improves the
queries targeted by that policy at the same privacy budget.

Across both datasets, the answer is **yes for some queries, but not
universally**.

- Policy-aware AIM improved many wide range queries.
- The improvement was strongest under bounded DP.
- General three-way marginal accuracy was about 5% worse under bounded DP and
  15% worse under unbounded DP on average.
- At the largest budget, bounded policy and bounded standard-DP AIM were tied on
  general error, while the widest age-query error fell from 113.4 to 32.0
  records.
- On Diabetes, policy-aware AIM improved 89% of bounded range comparisons and
  47% of unbounded comparisons. Its general workload ratio averaged 0.99 under
  bounded privacy and 1.01 under unbounded privacy.
- The widest Diabetes BMI ranges at the largest budget fell from 105.9 to 14.9
  records under bounded privacy and from 75.1 to 24.9 under unbounded privacy.

The result is best described as a trade-off:

> The policy moves accuracy toward the questions it was designed to answer.

It should not be presented as evidence that Blowfish is always more accurate or
more private. A Blowfish policy deliberately changes which distinctions receive
direct protection, so the policy itself must be justified.

## What can be claimed

For these Adult and Diabetes datasets, their declared policies, these budgets,
and this implementation, graph-based measurements improve wide interval counts
most reliably under bounded DP. The effect on general marginal accuracy is
dataset- and budget-dependent: it is worse overall on Adult and nearly neutral
on Diabetes.

## What cannot be claimed

- Two datasets are not enough to establish a general result across domains.
- Downstream tasks such as classification were not evaluated.
- The experiment scores a fitted probabilistic model, not an exported
  synthetic CSV.
- Five seeds are enough for a small experiment, but not for a broad statistical
  claim.
- The experiment does not prove that the selected policy is the best or safest
  policy for Adult or Diabetes.

## A sensible next step

Keep the current experiment as the baseline. If the project needs one extension,
apply the Blowfish transform only to marginals containing an ordered attribute.
The current results show that these are where the range-query benefit occurs,
while policy transforms on purely categorical marginals add complexity without
helping the evaluated range queries.

The supporting measurements are in the primary study's
[`ADULT_RESUME.md`](../experiment/studies/policy_comparison/ADULT_RESUME.md) and
[`DIABETES_RESUME.md`](../experiment/studies/policy_comparison/DIABETES_RESUME.md).
