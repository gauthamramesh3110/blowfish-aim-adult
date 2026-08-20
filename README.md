# Blowfish-Aware AIM Policy Comparisons

This is a small research experiment about **differentially private synthetic
data**. It compares ordinary AIM with a version of AIM that uses a Blowfish
privacy policy.

The main question is:

> Can a Blowfish policy improve the accuracy of the queries it is designed for,
> and what accuracy is lost elsewhere?

The primary experiments use the Adult census and BRFSS diabetes-indicator
datasets. Each dataset is evaluated in the same four configurations.

| Neighbouring-dataset rule | Standard-DP AIM | Blowfish-aware AIM |
|---|---|---|
| **Bounded**: replace one person's row | `bounded-standard` | `bounded-policy` |
| **Unbounded**: add or remove one person's row | `unbounded-standard` | `unbounded-policy` |

This is the project's **2 × 2 experiment**. Each comparison uses the same
privacy budget and random seeds.

## The idea in plain language

Standard differential privacy tries to hide every allowed change to one
person's record. Blowfish lets us describe more specific protection using a
graph.

For example, the age policy connects values within seven encoded age steps
(roughly seven years). An edge means: "the mechanism must make these two values
difficult to distinguish." The policy-aware mechanism adds noise using this
graph instead of treating all age values in exactly the same way.

This creates a trade-off:

- it can answer **wide interval questions** such as “how many people are aged
  30–60?” more accurately;
- it may be less accurate for individual histogram cells or unrelated queries.

That trade-off—not “Blowfish is always better”—is what the experiment tests.

## What one run does

```text
Adult CSV
   ↓
encode the 14 attributes as integers
   ↓
measure every one-way marginal with noise
   ↓
repeat 10 times:
    choose a useful two-way marginal (SELECT)
    measure it with noise (MEASURE)
    refit the probabilistic model
   ↓
fitted synthetic-data model
   ↓
compare its marginals with the real data
```

The policy version changes how measurements are represented and noised. The
selection and fitting loop remains the same.

## Adult baseline result

The result is a trade-off, with the clearest benefit under bounded DP:

- For general three-way marginals, the Blowfish version had about **5% more
  error under bounded DP** and **15% more under unbounded DP**, averaged across
  the five privacy budgets.
- For range queries, the Blowfish version was better in **63% of the bounded
  comparisons**, but only **27% of the unbounded comparisons**.
- At the largest privacy budget, the widest age queries had **32.0 records of
  error** with bounded Blowfish, compared with **113.4** for bounded
  standard-DP AIM.

So the simple conclusion is:

> The Blowfish policy helps the wide range queries it was designed for,
> especially with bounded neighbours, but it does not improve overall accuracy.

See [the Adult policy-comparison résumé](experiment/studies/policy_comparison/ADULT_RESUME.md)
for the supporting tables and [the conclusion](docs/conclusions.md) for the
interpretation.

## BRFSS diabetes result

The same 100-run protocol was repeated on all 22 attributes and 253,680 rows of
the unbalanced three-class diabetes dataset:

- General three-way error averaged `0.99x` policy/standard under bounded
  privacy and `1.01x` under unbounded privacy.
- Policy-aware AIM improved **89% of bounded range comparisons** and **47% of
  unbounded range comparisons**.
- For the widest BMI ranges at the largest budget, error fell from 105.9 to
  14.9 records under bounded privacy, and from 75.1 to 24.9 under unbounded
  privacy.

This second dataset supports the bounded range-query benefit while showing
that the general-accuracy cost is dataset-dependent. See the
[Diabetes résumé](experiment/studies/policy_comparison/DIABETES_RESUME.md) for
the policy, tables, figures, and limitations.

## Important scope note

The experiment currently evaluates the **fitted probabilistic model**, which is
the main output of the AIM algorithm. It does not save a sampled synthetic CSV.
Private-PGM can sample records from the model, but sampling adds another source
of random error. The current measurements therefore isolate the mechanism more
cleanly, but the repository should not be described as delivering a final
synthetic Adult CSV.

## Where to start in the code

Read these files in this order:

1. [`experiment/studies/policy_comparison/run.py`](experiment/studies/policy_comparison/run.py)
   — runs the four configurations.
2. [`experiment/mechanism/aim.py`](experiment/mechanism/aim.py) — the
   select–measure–fit loop.
3. [`experiment/mechanism/datasets/adult.py`](experiment/mechanism/datasets/adult.py)
   — the Adult attributes and their policy graphs.
   The parallel Diabetes declaration is
   [`datasets/diabetes.py`](experiment/mechanism/datasets/diabetes.py).
4. [`experiment/evaluation/metrics.py`](experiment/evaluation/metrics.py) — the
   two accuracy measures.
5. [`experiment/mechanism/policy.py`](experiment/mechanism/policy.py) — the
   graph transform. You only need its public `graph` and `transform` ideas to
   explain the experiment. The direct matrix implementation is isolated in
   `experiment/mechanism/_dense_solver.py`.

For a short walkthrough of how the files connect, read
[`docs/architecture.md`](docs/architecture.md).

## Reproduce the saved results

The existing result file can be analysed without rerunning the experiment:

```bash
export PYTHONPATH=experiment/mechanism:experiment/evaluation
.venv/bin/python experiment/studies/policy_comparison/analyze.py
```

This prints the headline findings. Add `--full` for every
budget-by-attribute table.

To regenerate the figures:

```bash
.venv/bin/python experiment/studies/policy_comparison/figures.py
```

For a shorter end-to-end check, run one budget and one seed across all four
configurations. It writes a separate file so it cannot overwrite the full
results:

```bash
.venv/bin/python experiment/studies/policy_comparison/run.py --quick
# -> experiment/results/policy_comparison/adult/quick.json
```

To rerun all 100 experiments (about 2.8 hours on the machine used for this
project):

```bash
.venv/bin/python experiment/studies/policy_comparison/run.py
```

Adult's saved sweep, log, and figures live in the `adult/` subdirectories next
to Diabetes:

- `experiment/results/policy_comparison/adult/`
- `docs/figures/policy_comparison/adult/`

For Diabetes, add `--dataset diabetes`. Its saved sweep and log live under
`experiment/results/policy_comparison/diabetes/`; the measured run took
2 h 53 m 42 s. Analyze and render it with:

```bash
.venv/bin/python experiment/studies/policy_comparison/analyze.py \
  experiment/results/policy_comparison/diabetes/sweep.json
.venv/bin/python experiment/studies/policy_comparison/figures.py \
  experiment/results/policy_comparison/diabetes/sweep.json \
  --out-dir docs/figures/policy_comparison/diabetes
```

The sweep is:

```text
5 privacy budgets × 4 configurations × 5 random seeds = 100 runs
```

All commands must be run from the project root with `PYTHONPATH` set as shown.

## Studies

- [`policy_comparison/`](experiment/studies/policy_comparison/) contains the
  primary 2 × 2 sweep, analyzer, figures, résumés, and reproduction guide.
- [`age_theta/`](experiment/studies/age_theta/) contains the isolated
  fixed-budget study of age's threshold radius.

Each study owns its orchestration and reporting code, while sharing the same
mechanism and evaluation helpers.

## Documentation levels

- [Architecture](docs/architecture.md): short code walkthrough.
- [Adult policy-comparison résumé](experiment/studies/policy_comparison/ADULT_RESUME.md):
  essential measurements from the Adult sweep.
- [Diabetes policy-comparison résumé](experiment/studies/policy_comparison/DIABETES_RESUME.md):
  the second dataset's policy, measurements, figures, and limitations.
- [Age-threshold résumé](experiment/studies/age_theta/AGE_THETA_RESUME.md): the focused
  theta sensitivity study.
- [Conclusions](docs/conclusions.md): what can and cannot be claimed.
- [Technical specification](docs/policy-aware-aim-spec.md): detailed formulas,
  privacy accounting, and regression values. This is reference material.
