# Blowfish-aware AIM

This repository asks a focused question:

> At the same privacy budget, can a Blowfish policy make AIM more accurate for
> the queries that policy targets, and what accuracy is lost elsewhere?

The experiment compares standard-DP AIM with policy-aware AIM on the
[UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult) and BRFSS diabetes
dataset.

| Neighbor rule | Standard measurement | Policy measurement |
|---|---|---|
| Bounded: replace one row | `bounded-standard` | `bounded-policy` |
| Unbounded: add or remove one row | `unbounded-standard` | `unbounded-policy` |

Budgets, seeds, preprocessing, AIM rounds, fitting, and evaluation are held
fixed within each comparison.

> **Result status:** all three committed sweeps were regenerated with the
> current fixed-width encoding, threshold-only policies, and simplified
> mechanism.

## Finding

Blowfish shifts accuracy toward range queries over ordered attributes. The
gain is strongest under bounded privacy and for wide intervals; it is not a
general accuracy improvement.

| Dataset | General workload, policy / standard | Bounded range wins | Unbounded range wins |
|---|---:|---:|---:|
| Adult | 0.99 bounded; 1.07 unbounded | 97% | 57% |
| Diabetes | 1.00 bounded; 1.00 unbounded | 87% | 46% |

Lower ratios are better. Two examples at the largest budget:

- Adult's widest available bounded age-range error fell from 33.3 to 13.6 records.
- Diabetes's 11–20-bin bounded BMI-range error fell from 35.9 to 10.6 records.

These policies protect nearby values directly and relax protection between
distant values. Better range accuracy is therefore a policy trade-off, not
free utility or stronger privacy.

## How one run works

1. Load and encode one dataset.
2. Measure every one-way marginal with noise.
3. Repeat ten times: privately select a two-way marginal, measure it, and refit
   a Private-PGM model.
4. Evaluate the fitted model on all three-way marginals and on interval counts
   over ordered attributes.

Standard AIM noises marginal cells. Policy-aware AIM first represents a
marginal through its Blowfish graph and adds noise in that graph’s edge space.
The rest of AIM is unchanged.

The experiment evaluates the fitted model, not a sampled synthetic CSV. No
full joint table is ever formed.

## Read next

- [Study method](experiment/studies/policy_comparison/README.md): mechanism,
  protocol, metrics, and privacy semantics.
- [Adult policy](experiment/studies/policy_comparison/adult/POLICY.md) and
  [result](experiment/studies/policy_comparison/adult/RESULT.md).
- [Diabetes policy](experiment/studies/policy_comparison/diabetes/POLICY.md)
  and [result](experiment/studies/policy_comparison/diabetes/RESULT.md).
- [Age-threshold study](experiment/studies/theta_sweep/adult/age/README.md).
- [Architecture](docs/ARCHITECTURE.md): how the code fits together.
- [Conclusions](docs/CONCLUSIONS.md): supported claims and limitations.

## Reproduce

Run commands from the repository root:

```bash
# Run the Adult, Diabetes, and theta sweeps concurrently.
.venv/bin/python -m experiment.studies.run_all

# Read the saved Adult results.
.venv/bin/python -m experiment.studies.policy_comparison.analyze

# Four-arm smoke test: largest budget and seed 0.
.venv/bin/python -m experiment.studies.policy_comparison.run --quick

# Full Adult sweep: 5 budgets × 4 arms × 5 seeds = 100 runs.
.venv/bin/python -m experiment.studies.policy_comparison.run
```

Add `--quick` to the parallel command for a concurrent smoke test. Each child
uses a distinct JAX cache and writes only its own study result file.

For Diabetes, add `--dataset diabetes`. Saved results live under
`experiment/studies/policy_comparison/<dataset>/results/`; figures live beside each
dataset’s study documents.

The full commands and output paths are in the
[study README](experiment/studies/policy_comparison/README.md).
