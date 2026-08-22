# Policy comparison study

> **Result status:** the committed Adult and Diabetes sweeps use the current
> fixed-width encoding, threshold-only policies, and readable JSON schema.

This study compares standard-DP AIM with Blowfish-aware AIM while changing
only two choices:

| | Standard measurement | Blowfish measurement |
|---|---|---|
| Bounded neighbors: replace one row | `bounded-standard` | `bounded-policy` |
| Unbounded neighbors: add or remove one row | `unbounded-standard` | `unbounded-policy` |

Every comparison uses the same data, privacy budget, random seeds, AIM rounds,
fitting settings, and evaluation workload.

Dataset-specific details are kept beside their results:

- [Adult policy](adult/POLICY.md) and [Adult result](adult/RESULT.md)
- [Diabetes policy](diabetes/POLICY.md) and
  [Diabetes result](diabetes/RESULT.md)

Each dataset has two independent declarations. `encoding.py` converts the CSV
to integer records and public domain sizes. `policy_spec.py` lists only the
attributes with threshold graphs and their radii; every omitted attribute gets
a full graph. Graph construction never inspects raw values or bin definitions.

## What the experiment tests

AIM repeatedly measures small marginals and fits a consistent probabilistic
model:

```text
measure all one-way marginals
        ↓
SELECT a useful two-way marginal
        ↓
MEASURE it with calibrated noise
        ↓
refit the Private-PGM model
        ↓
repeat for ten rounds
```

Standard AIM adds noise directly to marginal cells. The policy arm first maps
the marginal into the edge space of a Blowfish graph and adds noise there. The
question is whether that representation improves interval counts over ordered
attributes without harming general marginal accuracy too much.

## Blowfish policies

Each attribute has one public graph. An edge means that the two connected
values must be hard to distinguish.

| Graph | Use | Privacy meaning |
|---|---|---|
| Full | Unordered or sensitive values | Every pair within that attribute is directly protected; no categorical partition is disclosed. |
| Threshold | Ordered values | Values within radius `theta` are directly protected; protection weakens with distance. |

Graphs for a multi-attribute marginal are combined by Cartesian product. The
policy-aware release is the minimum-norm edge representation

```text
Q_G = P_Gᵀ (P_G P_Gᵀ)⁻¹
x_G = Q_G x
```

where `P_G` is the graph’s signed incidence matrix, stored as a SciPy
`csc_array` with at most two nonzeros per edge column. Gaussian noise is added
to `x_G`, and Private-PGM uses `Q_G` to compare model predictions with
measurements in the same edge space. `Q_G` is the minimum-norm right inverse;
the rectangular `P_G` is not inverted. The transform is lossless before noise.

The exact L2 sensitivity is derived from the graph’s effective resistance. It
depends only on the public policy, not on the data. The implementation computes
it directly from the dense inverse Laplacian stored beside `P_G`; it never
approximates this privacy parameter.

## Why bounded and unbounded differ

- Under **bounded privacy**, one row changes value and the row count is public.
  A threshold graph can make wide ranges depend mainly on their boundaries,
  allowing interior errors to cancel.
- Under **unbounded privacy**, one row may be added or removed and the row count
  is private. Every cell connects to the absent-record vertex. Those extra
  edges reduce the cancellation benefit for wide ranges.

This is why the policy is expected to help range queries more reliably under
bounded privacy.

All categorical attributes use full graphs. The implementation deliberately
does not offer disconnected category partitions.

## AIM and privacy budget

Budget is tracked in zCDP:

- Gaussian measurement cost: `rho = 1 / (2 sigma²)`.
- Exponential selection cost: `rho = epsilon² / 8`.
- Warm start: 10% for all one-way marginals and, when unbounded, the row count.
- Ten rounds: 45% for SELECT and 45% for MEASURE.

SELECT uses the current model error minus the expected noise cost of a
candidate. In the policy arm, that penalty is computed in the representation
actually released. Inference uses Private-PGM mirror descent with 1,000
iterations per round and 5,000 for the final fit. This conservative setting was
retained for the regenerated sweeps; a separate convergence study could test a
lower value.

True one- and two-way marginals are cached within a process. This avoids
rescanning the source data across rounds and seeds but does not change any
release or privacy accounting.

## Protocol

Each dataset runs:

```text
5 budgets × 4 arms × 5 paired seeds = 100 runs
```

| Setting | Value |
|---|---|
| `rho` | 0.000625, 0.0025, 0.01, 0.04, 0.16 |
| seeds | 0–4 |
| rounds | 10 |
| candidates | every two-way marginal |
| workload | every three-way marginal, uniformly weighted |
| output scored | fitted model, not sampled records |

“Three-way” means a table crossing three attributes, such as
`age × workclass × income`. Evaluating every such marginal tests broad
cell-level accuracy without ever constructing the full joint distribution.

## Metrics

Lower is better for both metrics.

| Metric | What it measures |
|---|---|
| Three-way workload error | Mean normalized L1 error across all three-way marginals. This is AIM’s general-accuracy metric. |
| Range error by width | Mean absolute error for every interval on each ordered attribute, grouped by interval width. This targets threshold policies. |

Range results are never pooled into one number because narrow and wide
intervals can move in opposite directions. Reports compare policy with
standard DP only at the same budget and under the same neighbor rule.

## Scope and limitations

- Results cover two datasets, manually chosen policies, and five seeds.
- The fitted model is evaluated directly; sampling a synthetic CSV would add
  another source of error.
- Ordered domains use fixed-width public bounds. The chosen widths remain
  modelling assumptions and should be justified for a deployment.
- Categorical codes are discovered from the public benchmark files. A private
  deployment would need a public category universe instead.
- The evaluation workload does not guide SELECT; every candidate has equal
  weight.
- Ten rounds measure only a fraction of the two-way candidates, especially for
  Diabetes.
- No classifier, downstream task, or inference attack was evaluated.
- The dense policy solver accepts at most 7,000 cells, so policy transforms are
  limited to one- and two-way marginals in these studies.

## Commands

Run from the repository root:

```bash
# Adult: analyze saved data, smoke test, full sweep, figures.
.venv/bin/python -m experiment.studies.policy_comparison.analyze
.venv/bin/python -m experiment.studies.policy_comparison.run --quick
.venv/bin/python -m experiment.studies.policy_comparison.run
.venv/bin/python -m experiment.studies.policy_comparison.figures

# Diabetes equivalents.
.venv/bin/python -m experiment.studies.policy_comparison.run --dataset diabetes --quick
.venv/bin/python -m experiment.studies.policy_comparison.run --dataset diabetes
.venv/bin/python -m experiment.studies.policy_comparison.analyze experiment/studies/policy_comparison/diabetes/results/sweep.json
.venv/bin/python -m experiment.studies.policy_comparison.figures experiment/studies/policy_comparison/diabetes/results/sweep.json --out-dir experiment/studies/policy_comparison/diabetes/figures
```

Saved results are under
`experiment/studies/policy_comparison/<dataset>/results/`, beside each study's
policy, figures, and interpretation.
Quick runs use separate ignored files and cannot overwrite a full sweep.

Each sweep is one pretty-printed JSON document with readable `domain`,
`encoding`, `thresholds`, `grid`, and `runs` sections. Runs use attribute names,
`bounded`/`unbounded`, and `standard`/`policy`; no numeric axis decoding is
required.

## Sources

The implementation builds on AIM (McKenna et al., 2022), Blowfish Privacy (He,
Machanavajjhala, and Ding, 2014), the policy-aware algorithm design of Haney,
Machanavajjhala, and Ding (2015), Private-PGM (McKenna, Sheldon, and Miklau,
2019), and the Matrix Mechanism (Li et al., 2010). Copies are in
[`docs/papers/`](../../../docs/papers/).
