# Conclusions

> **Historical analysis:** these conclusions describe the previous
> quantile/rank and Adult-partition configuration. They are stale for the
> current fixed-width, full-categorical policy until the sweeps are rerun.

The experiment asked whether a Blowfish policy can improve the queries it was
designed for at the same privacy budget as standard-DP AIM.

The answer is qualified:

> Policy-aware AIM improves many wide range queries, especially under bounded
> privacy, but it is not uniformly more accurate.

## Evidence

| Dataset | General workload, policy / standard | Bounded range wins | Unbounded range wins |
|---|---:|---:|---:|
| Adult | 1.05 bounded; 1.15 unbounded | 63% | 27% |
| Diabetes | 0.99 bounded; 1.01 unbounded | 89% | 47% |

Lower workload ratios are better. The broad accuracy cost is clear on Adult
and nearly neutral on Diabetes, so it is dataset-dependent.

The clearest range results occur at the largest budget:

- Adult’s widest bounded age-range error falls from 113.4 to 32.0 records.
- Diabetes’s widest bounded BMI-range error falls from 105.9 to 14.9 records.

Bounded privacy benefits more because threshold graphs let errors inside a
wide interval cancel. Under unbounded privacy, every cell also connects to the
absent-record vertex, reducing that cancellation.

## Interpretation

Blowfish does not provide free utility. It changes the privacy promise:
nearby ordered values receive direct protection, while distant values do not.
Adult’s bounded partition policies also disclose coarse group membership.
Those choices must be justified independently of the measured accuracy.

The result supports a narrow claim: for these datasets, policies, budgets, and
implementation, graph-based measurements target wide interval counts most
reliably under bounded privacy.

It does not establish that Blowfish is always more accurate, that these are the
best policies, or that the result generalizes beyond these two datasets.
Downstream tasks, sampled synthetic CSVs, and inference attacks were not tested.

## Next experiment

Apply the graph transform only to measured marginals containing an ordered
attribute. The current study transforms every marginal, including categorical
ones that cannot help the evaluated range workload. Testing this variant would
show whether the range gains can be kept with less general-accuracy cost.

See the [Adult result](../experiment/studies/policy_comparison/adult/RESULT.md)
and [Diabetes result](../experiment/studies/policy_comparison/diabetes/RESULT.md)
for the full measurements.

The Adult sweep predates the dense solver, but a four-arm check reproduced its
selected marginals and workload errors within `5.3e-7`. The Diabetes sweep was
run with the current solver.
