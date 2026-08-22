# Blowfish-aware AIM

This repository asks a focused question:

> At the same privacy budget, can a Blowfish policy make AIM more accurate for
> the queries that policy targets, and what accuracy is lost elsewhere?

The experiment compares standard-DP AIM with policy-aware AIM on the Adult
census and BRFSS diabetes datasets.

| Neighbour rule | Standard measurement | Policy measurement |
|---|---|---|
| Bounded: replace one row | `bounded-standard` | `bounded-policy` |
| Unbounded: add or remove one row | `unbounded-standard` | `unbounded-policy` |

Budgets, seeds, preprocessing, AIM rounds, fitting, and evaluation are held
fixed within each comparison.

> **Result status:** the reported findings below come from the previous
> quantile/rank and Adult-partition configuration. The current mechanism uses
> fixed-width numeric bins and full categorical graphs; its sweeps have not yet
> been regenerated.

## Historical finding

Blowfish shifts accuracy toward range queries over ordered attributes. The
gain is strongest under bounded privacy and for wide intervals; it is not a
general accuracy improvement.

| Dataset | General workload, policy / standard | Bounded range wins | Unbounded range wins |
|---|---:|---:|---:|
| Adult | 1.05 bounded; 1.15 unbounded | 63% | 27% |
| Diabetes | 0.99 bounded; 1.01 unbounded | 89% | 47% |

Lower ratios are better. Two examples at the largest budget:

- Adult’s widest bounded age-range error fell from 113.4 to 32.0 records.
- Diabetes’s widest bounded BMI-range error fell from 105.9 to 14.9 records.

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

Run commands from the repository root with the module paths set:

```bash
export PYTHONPATH=experiment/mechanism:experiment/evaluation:experiment/studies

# Read the saved Adult results.
.venv/bin/python experiment/studies/policy_comparison/analyze.py

# Four-arm smoke test: largest budget and seed 0.
.venv/bin/python experiment/studies/policy_comparison/run.py --quick

# Full Adult sweep: 5 budgets × 4 arms × 5 seeds = 100 runs.
.venv/bin/python experiment/studies/policy_comparison/run.py
```

For Diabetes, add `--dataset diabetes`. Saved results live under
`experiment/results/policy_comparison/<dataset>/`; figures live beside each
dataset’s study documents.

The full commands and output paths are in the
[study README](experiment/studies/policy_comparison/README.md).
