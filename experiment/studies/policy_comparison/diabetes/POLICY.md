# Diabetes data and policy

This study uses the unbalanced three-class file from the
[Diabetes Health Indicators dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset/data),
derived from the [2015 BRFSS](https://www.cdc.gov/brfss/annual_data/annual_2015.html).
It contains 253,680 responses and all 22 supplied attributes.

See the [shared method](../README.md), the [measured result](RESULT.md), and the
executable declaration in
[`datasets/diabetes.py`](../../../mechanism/datasets/diabetes.py).

## Data

The outcome has 213,703 no-diabetes or pregnancy-only rows, 4,631 prediabetes
rows, and 35,346 diabetes rows. The cleaned file has no survey weights, so the
study evaluates empirical counts rather than population estimates.

Ordered BRFSS codes are encoded by observed-value rank without quantile
binning. The observed domains are learned from the data without a separate
privacy budget; a deployment should declare them publicly or learn them
privately.

## Attribute policies

The policy is conservative: the outcome, income, and every binary indicator
use full graphs. Only naturally ordered, non-outcome attributes use threshold
graphs. There are no partition graphs and therefore no exact block disclosure.

| Attributes | Domain | Policy |
|---|---:|---|
| `diabetes_status` | 3 | full |
| `high_blood_pressure`, `high_cholesterol`, `cholesterol_checked` | 2 each | full |
| `smoker`, `stroke`, `heart_disease_or_attack`, `physical_activity` | 2 each | full |
| `fruit_daily`, `vegetables_daily`, `heavy_alcohol_consumption` | 2 each | full |
| `has_healthcare`, `no_doctor_due_to_cost`, `difficulty_walking`, `sex` | 2 each | full |
| `bmi` | 84 observed values | threshold `theta=2` |
| `general_health` | 5 levels | threshold `theta=1` |
| `mental_health_days`, `physical_health_days` | 31 values each | threshold `theta=3` |
| `age` | 13 BRFSS bands | threshold `theta=1` |
| `education` | 6 levels | threshold `theta=1` |
| `income` | 8 brackets | full |

Threshold edges mean “nearby on this declared scale,” not clinical similarity.
The radii are experimental privacy semantics, not medical recommendations.

## Schema checks

```text
records             = 253680
attributes          = 22
ordinal axes        = bmi, general_health, mental_health_days,
                      physical_health_days, age, education
two-way candidates  = 231
three-way workload  = 1540 marginals
largest two-way     = bmi × mental_health_days = 2604 cells
```

The mechanism self-tests use Adult’s exact reference values, but the same
schema-driven mechanism and cache isolation are exercised by the Diabetes
smoke and full sweeps.
