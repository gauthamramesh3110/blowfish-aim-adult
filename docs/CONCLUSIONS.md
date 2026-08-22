# Conclusions

The experiment asked whether a Blowfish threshold policy can improve the
ordered range queries it names at the same zCDP budget as standard-DP AIM.
All results below come from the current fixed-width encoding and threshold-only
policy implementation.

The answer is qualified:

> Policy-aware AIM improves most bounded range-query comparisons while leaving
> general accuracy nearly unchanged in these two datasets. Under unbounded
> privacy, the result is less reliable and strongly attribute-dependent.

## Evidence

| Dataset | General workload, policy / standard | Bounded range wins | Unbounded range wins |
|---|---:|---:|---:|
| Adult | 0.99 bounded; 1.07 unbounded | 112/115 (97%) | 65/115 (57%) |
| Diabetes | 1.00 bounded; 1.00 unbounded | 83/95 (87%) | 44/95 (46%) |

Lower workload ratios are better. Adult's bounded general workload is
effectively neutral and Diabetes is neutral under both relations. Adult's
unbounded policy arm has 7% more general error on average.

At the largest budget (`rho=0.16`):

- Adult's widest available bounded age-range error falls from 33.3 to 13.6
  records; the corresponding unbounded error falls from 29.8 to 23.0.
- Diabetes's 11–20-bin bounded BMI error falls from 35.9 to 10.6 records; the
  corresponding unbounded error falls from 28.2 to 25.5.
- Adult's strongest bounded example is final-weight ranges wider than 20 bins,
  where error falls from 57.8 to 15.9 records.

The focused age sweep confirms that the policy radius matters. With 16 public
five-year age bins, `theta=1` gives the strongest bounded gains. At the study's
declared `theta=2`, the widest available age-range ratios are 0.41 bounded and
0.77 unbounded. As the graph approaches complete at `theta=15`, wide bounded
ranges still improve, but short unbounded ranges become substantially worse.
At that radius the age graph is complete, but the other attribute policies and
the minimum-norm edge measurement remain in place, so the policy arm is not the
direct-count standard-DP arm and its error need not match it.

## Interpretation

Threshold policies do not create free utility. They change which substitutions
receive direct protection. In the bounded relation, a wide interval can be
represented mainly through boundary edges, allowing interior contributions to
cancel. Under unbounded privacy every cell also has a bottom edge, weakening
that cancellation.

The aggregate win rates are not sufficient by themselves. For example,
Diabetes mental-health intervals 6–10 bins wide are 1.23 times worse under the
bounded policy at every budget, even though most other bounded comparisons
improve. A deployment should therefore declare its important range workload
before choosing the graph and radius.

The result supports a narrow claim: for these datasets, policies, budgets, and
implementation, threshold-aware measurements target bounded interval counts
without a broad utility penalty. It does not establish that Blowfish is always
more accurate, that these radii are optimal, or that the result generalizes
beyond these two datasets.

The fitted model was evaluated directly. Sampled synthetic CSVs, downstream
tasks, survey-weighted population estimates, and inference attacks were not
tested. Numeric bounds and bin widths are public modelling assumptions;
categorical universes would also need to be public in a real deployment.

See the [Adult result](../experiment/studies/policy_comparison/adult/RESULT.md),
[Diabetes result](../experiment/studies/policy_comparison/diabetes/RESULT.md),
and [age-threshold result](../experiment/studies/theta_sweep/adult/age/RESULT.md)
for the complete readings and generated figures.
