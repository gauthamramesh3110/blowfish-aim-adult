# Diabetes data and policy

This study uses the unbalanced three-class file from the
[Diabetes Health Indicators dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset/data),
derived from the [2015 BRFSS](https://www.cdc.gov/brfss/annual_data/annual_2015.html).
It contains 253,680 responses and all 22 supplied attributes.

See the [shared method](../README.md), the
[measured result](RESULT.md), and the executable declaration in
[`dataset.py`](dataset.py).

## Data

The outcome has 213,703 no-diabetes or pregnancy-only rows, 4,631 prediabetes
rows, and 35,346 diabetes rows. The cleaned file has no survey weights, so the
study evaluates empirical counts rather than population estimates.

Ordered attributes use public fixed-width domains. BMI uses five-point bins;
mental- and physical-health-day counts use five-day bins. General health, age
band, and education retain their supplied one-level code widths.

## Attribute policies

The policy is conservative: the outcome, income, and every binary indicator
use full graphs. Only naturally ordered, non-outcome attributes use threshold
graphs.

| Attributes | Domain | Policy |
|---|---:|---|
| `diabetes_status` | 3 | full |
| `high_blood_pressure`, `high_cholesterol`, `cholesterol_checked` | 2 each | full |
| `smoker`, `stroke`, `heart_disease_or_attack`, `physical_activity` | 2 each | full |
| `fruit_daily`, `vegetables_daily`, `heavy_alcohol_consumption` | 2 each | full |
| `has_healthcare`, `no_doctor_due_to_cost`, `difficulty_walking`, `sex` | 2 each | full |
| `bmi` | 18 five-point bins over `[10, 100)` | threshold `theta=1` |
| `general_health` | 5 levels | threshold `theta=1` |
| `mental_health_days`, `physical_health_days` | 7 five-day bins over `[0, 35)` | threshold `theta=1` |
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
largest two-way     = bmi × age = 234 cells
```

The committed sweep was produced with the previous observed-rank encoding and
is stale for this fixed-width policy. It must be regenerated before drawing
utility conclusions.
