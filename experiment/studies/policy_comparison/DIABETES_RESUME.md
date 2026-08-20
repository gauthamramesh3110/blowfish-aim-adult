# BRFSS diabetes policy-comparison résumé

## Data and policy

The experiment uses the unbalanced three-class file from Alex Teboul's
[Diabetes Health Indicators dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset/data),
derived from the CDC's [2015 BRFSS](https://www.cdc.gov/brfss/annual_data/annual_2015.html).
It contains 253,680 responses and 22 attributes. `Diabetes_012` has 213,703
no-diabetes/pregnancy-only rows, 4,631 prediabetes rows, and 35,346 diabetes
rows. The source is CC0.

The policy is deliberately conservative on the outcome and categorical health
indicators. Diagnosis uses a full `K3` graph; income uses full `K8`; every
binary attribute, including sex, uses full `K2`. Only naturally ordered,
non-target axes receive local threshold graphs:

| attribute | observed domain | policy |
|---|---:|---|
| BMI | 84 ordered values | threshold 2 |
| general health | 5 levels | threshold 1 |
| mental-health days | 31 values | threshold 3 |
| physical-health days | 31 values | threshold 3 |
| age | 13 BRFSS bands | threshold 1 |
| education | 6 levels | threshold 1 |

There are no partition graphs: the policy never publishes a health or
socioeconomic block. The executable declaration is in
`experiment/mechanism/datasets/diabetes.py`.

## Experiment

The Adult protocol is unchanged: five zCDP budgets, four mechanism arms, five
seeds, ten AIM rounds, and 1,000 fit iterations. All 22 attributes are included,
giving 231 selectable two-way marginals and 1,540 three-way workload marginals.
The 100 runs completed in 10,422 seconds (2 h 53 m 42 s).

![Three-way workload error](../../../docs/figures/policy_comparison/diabetes/workload-error.svg)

### General three-way accuracy

Policy-aware AIM is slightly better under bounded privacy at the three lowest
budgets, effectively tied at `rho=0.04`, and 1.2% worse at `rho=0.16`. Under
unbounded privacy it is tied only at `rho=0.0025` and otherwise adds 0.5% to
2.4% error.

| rho | bounded standard | bounded policy | ratio | unbounded standard | unbounded policy | ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 0.000625 | 0.119174 | 0.115961 | 0.973 | 0.115075 | 0.117825 | 1.024 |
| 0.0025 | 0.112583 | 0.110440 | 0.981 | 0.111547 | 0.111542 | 1.000 |
| 0.01 | 0.111613 | 0.110355 | 0.989 | 0.110119 | 0.112743 | 1.024 |
| 0.04 | 0.109698 | 0.109781 | 1.001 | 0.109187 | 0.109711 | 1.005 |
| 0.16 | 0.107891 | 0.109208 | 1.012 | 0.107753 | 0.108774 | 1.009 |

Averaged across the five budget-level ratios, policy/standard is `0.99` under
bounded privacy and `1.01` under unbounded privacy. The transform therefore
does not impose the broad general-accuracy penalty seen on Adult, but neither
does it dominate standard DP at every budget.

### Range-query accuracy

![Every range-query comparison](../../../docs/figures/policy_comparison/diabetes/range-ratio-grid.svg)

Under bounded privacy, policy-aware AIM has lower range error in 107 of 120
attribute/budget/width cells (89%). Under unbounded privacy it wins 56 of 120
(47%). The distinction matters: unbounded bottom edges remain inside a range
and can erase the cancellation benefit of the threshold transform.

| attribute | bounded wins | mean ratio | unbounded wins | mean ratio |
|---|---:|---:|---:|---:|
| BMI | 24/25 | 0.450 | 15/25 | 1.034 |
| general health | 10/10 | 0.550 | 0/10 | 1.223 |
| mental-health days | 21/25 | 0.805 | 13/25 | 1.024 |
| physical-health days | 20/25 | 0.783 | 3/25 | 1.266 |
| age | 20/20 | 0.561 | 12/20 | 0.966 |
| education | 12/15 | 0.696 | 13/15 | 0.878 |

The strongest single reading is the widest BMI band at `rho=0.16`:

| relation | standard DP | policy | ratio |
|---|---:|---:|---:|
| bounded | 105.9 records | 14.9 records | 0.14 |
| unbounded | 75.1 records | 24.9 records | 0.33 |

![BMI range-query error](../../../docs/figures/policy_comparison/diabetes/range-bmi.svg)

The BMI aggregate under unbounded privacy still has a mean ratio above one:
the transform helps wide ranges strongly while losing on enough short ranges
to offset that gain. The ratio-by-width figure makes this tradeoff visible.

![Range ratios by attribute](../../../docs/figures/policy_comparison/diabetes/range-ratio-by-attribute.svg)

## Comparison with Adult

| dataset | bounded workload ratio | unbounded workload ratio | bounded range wins | unbounded range wins |
|---|---:|---:|---:|---:|
| Adult | 1.05 | 1.15 | 63% | 27% |
| Diabetes | 0.99 | 1.01 | 89% | 47% |

The direction of the main mechanism finding is consistent—bounded threshold
policies help range workloads more reliably—but its size and its cost on the
general workload are dataset-dependent. On Diabetes the bounded transform is
both more frequently useful for ranges and much closer to neutral on the
three-way workload.

## Limitations

- These are unweighted empirical counts. The cleaned CSV contains no BRFSS
  survey weights, so the results are not population estimates.
- The outcome is highly imbalanced, especially the prediabetes class. The
  workload weights every marginal cell uniformly rather than reweighting that
  class.
- BMI ranks and all observed domains are learned from the data, as in the Adult
  experiment. A deployment would have to declare those bins publicly in
  advance or account for learning them privately.
- A threshold policy protects local changes but permits more inference between
  distant values. The chosen radii are experimental privacy semantics, not a
  clinical recommendation.
- The dense policy solver still limits measurements to at most 7,000 cells.
  This schema's largest two-way marginal has 2,604 cells.

The complete measurements are in
`experiment/results/policy_comparison/diabetes/sweep.json`; the run transcript
is beside it in `sweep.log`.
