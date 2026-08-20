# Code walkthrough

This document explains enough of the code to present the experiment. The small
amount of matrix code is isolated in `_dense_solver.py`.

## The whole program in one picture

```text
studies/policy_comparison/run.py
 ├─ data.py + datasets/*.py        load and encode the chosen dataset
 ├─ aim.py                         run one AIM configuration
 │   ├─ policy.py                  apply Blowfish when requested
 │   │   └─ _dense_solver.py       direct matrix solver
 │   └─ pgm.py                     fit a Private-PGM model
 └─ metrics.py                     compare model with real data
      ↓
 experiment/results/policy_comparison/<dataset>/sweep.json
      ↓
 studies/policy_comparison/analyze.py and figures.py
```

The best reading order is the policy-comparison `run.py`, `aim.py`, one dataset
declaration (`adult.py` or `diabetes.py`), and `metrics.py`.
Treat `pgm.py` and `policy.py` as adapters with small public interfaces until
you need implementation details.

## What each file is responsible for

| File | Simple responsibility |
|---|---|
| `experiment/studies/policy_comparison/run.py` | Loops over budgets, configurations, and seeds; saves results. |
| `experiment/mechanism/aim.py` | Implements AIM's select–measure–fit loop. |
| `experiment/mechanism/datasets/*.py` | Lists each dataset's attributes, encodings, and declared policy. |
| `experiment/mechanism/data.py` | Reads the CSV and converts values to integer codes. |
| `experiment/mechanism/schema.py` | Stores attribute names, sizes, and graph types. |
| `experiment/mechanism/policy.py` | Builds and applies the Blowfish graph transform. |
| `experiment/mechanism/_dense_solver.py` | Builds and inverts the policy Laplacian. |
| `experiment/mechanism/pgm.py` | Connects this project to Private-PGM. |
| `experiment/evaluation/metrics.py` | Computes three-way and range-query error. |
| `experiment/evaluation/results.py` | Shared JSON-only result reader used by study reports. |
| `experiment/studies/policy_comparison/` | Primary 2 × 2 runner, reports, figures, and interpretation. |
| `experiment/studies/age_theta/` | Isolated fixed-rho age-threshold runner and reports. |

## The four configurations

Two independent choices are passed to `aim.run`:

```python
aim.run(..., bounded=True,  use_policy=False)  # bounded-standard
aim.run(..., bounded=True,  use_policy=True)   # bounded-policy
aim.run(..., bounded=False, use_policy=False)  # unbounded-standard
aim.run(..., bounded=False, use_policy=True)   # unbounded-policy
```

`bounded` selects the neighbouring-dataset rule:

- `True`: one person's row can be replaced; the number of rows is public.
- `False`: one person's row can be added or removed; the number of rows must
  also be protected.

`use_policy` selects the measurement:

- `False`: add Gaussian noise directly to marginal counts.
- `True`: transform the marginal using its Blowfish graph, then add noise.

The privacy budget and seeds are held fixed, making each row of the 2 × 2 a
fair standard-versus-policy comparison.

## One call to `aim.run`

The function has three stages.

### 1. Warm start

Every one-way marginal is measured with 10% of the privacy budget. This gives
the model a basic estimate of every attribute.

Under unbounded DP, the row count is also measured because adding or removing a
person changes it. Under bounded DP, the row count is fixed and public.

### 2. Ten AIM rounds

Each round does the following:

1. `select(...)` privately chooses the two-way marginal that the current model
   explains poorly and that is worth measuring.
2. `measure(...)` releases a noisy measurement of that marginal.
3. `pgm.fit(...)` updates the model using every measurement collected so far.

Half of each round's budget goes to selection and half to measurement.
Exact true one- and two-way marginals are cached inside the process because
SELECT revisits them across rounds and seeds. The cache changes no release or
privacy accounting; it only avoids rescanning large source datasets.

### 3. Final fit

After ten rounds, Private-PGM performs a longer fit and returns a probabilistic
model. Evaluation asks this model for marginals directly.

No 14-dimensional joint table is created: it would contain roughly
`9.4 × 10^14` cells. Private-PGM stores only the smaller pieces needed by the
measured marginals.

## What Blowfish changes

A policy graph is attached to each attribute in its `datasets/*.py`
declaration.

| Graph type | Meaning | Example |
|---|---|---|
| Threshold | Protect nearby ordered values | age values within 7 steps |
| Partition | Protect values within the same named group | work classes within a sector |
| Full | Protect every pair of values | sex or race |

For a measured marginal, `policy.graph(...)` combines the relevant attribute
graphs. `Graph.transform(x)` performs two operations:

```text
solve L z = x
return the difference z[source] - z[target] for every policy edge
```

These differences are the transformed edge weights. Gaussian noise is added
to them. `pgm.Transform` tells Private-PGM how predictions should be compared
with that noisy measurement.

For a presentation, this is enough:

> Standard-DP AIM noises histogram cells. Policy-aware AIM uses the policy graph
> to change the representation before adding noise. The rest of AIM still
> selects marginals and fits a model in the same loop.

`_dense_solver.py` builds `L`, calculates its inverse once, and reuses it. The
largest inverse is 359 MiB; AIM never builds policy transforms for marginals
above two dimensions.

## Evaluation

`metrics.py` reports two metrics:

- **Three-way workload error:** general cell-level accuracy over all 364
  three-way marginals. Lower is better.
- **Range-query error:** error when counting an interval on an ordered
  attribute, such as an age range. It is reported by interval width because
  Blowfish is expected to help wider intervals more.

The code evaluates the fitted model, not a sampled CSV. This avoids mixing
sampling error into the comparison.

## The privacy boundary

The repository separates the mechanism from evaluation:

```text
mechanism/   may inspect the real data and spend privacy budget
evaluation/  may compare the private output with the real data
```

Nothing in `mechanism/` may import `evaluation/`. Only orchestration runners
under `experiment/studies/` use both sides. Study analyzers consume saved JSON
only. This matters
because a deployed mechanism would not be allowed to use the real data again to
improve its output after seeing an evaluation score.

Check the boundary with:

```bash
rg -n "import (metrics|analyze|figures)" experiment/mechanism/
```

No output means the boundary is intact.

## Running and checking the code

From the project root:

```bash
export PYTHONPATH=experiment/mechanism:experiment/evaluation

.venv/bin/python experiment/studies/policy_comparison/analyze.py
.venv/bin/python experiment/mechanism/data.py       # inspect the dataset schema
.venv/bin/python experiment/mechanism/schema.py     # quick schema checks
.venv/bin/python experiment/mechanism/policy.py     # graph/math regression checks
.venv/bin/python experiment/mechanism/pgm.py        # Private-PGM adapter checks
.venv/bin/python experiment/mechanism/aim.py        # slower end-to-end smoke test
```

For a shorter end-to-end check of all four configurations:

```bash
.venv/bin/python experiment/studies/policy_comparison/run.py --quick
```

This writes `experiment/results/policy_comparison/adult/quick.json`. The full
sweep is intentionally separate because it takes hours:

```bash
.venv/bin/python experiment/studies/policy_comparison/run.py
```

## What not to simplify away

Some complexity protects correctness:

- Do not build the full joint distribution.
- Do not approximate the Blowfish sensitivity `Δ₂`; it sets the privacy noise.
- Keep the mechanism/evaluation boundary.
- Keep the schema in cache keys; different datasets can have different domain
  sizes for the same axis numbers.
- Keep `iters=1000`; the bounded-policy fit needs it to converge.

Everything else in the technical specification is supporting detail. Consult
[`policy-aware-aim-spec.md`](policy-aware-aim-spec.md) when changing the
algorithm or privacy accounting, not as the first explanation of the project.
