# Adaptive AIM with a privacy-budget savings bonus

## Score

Give a candidate's predicted accuracy gain an additive bonus for saving
measurement budget:

$$
s_\lambda(q)=G(q)+\lambda\left(1-\frac{\rho_{\rm measure}(q)}{b}\right).
$$

\(G(q)\) is the expected drop in mean normalized L1 over the original Adult
three-way tables, using the existing noisy one-update approximation. \(b\)
is the round's nominal measurement budget for a full histogram. \(\lambda\)
is measured in the same normalized error units as \(G\), so \(0.005\)
means 0.5 percentage points of error for saving a full nominal measurement
budget. \(\lambda=0\) ranks candidates by predicted gain alone.

At age \(\theta=4\), the equal-noise Blowfish price of the cheapest age-only
candidate is \(b/32\). It gets \(31\lambda/32\) as its bonus. An age-by-income
weighted count costs \(b/2\) under both policies, so it gets \(\lambda/2\).
Track these two kinds of savings separately. Relative to the nominal
histogram price, both are cheaper. Relative to **the same query at the same
noise under standard DP**, only the age-only query has a policy discount.
In the terminal round every affordable candidate has the same measurement
charge, so the bonus is zero. A discounted terminal query instead gets more
precision for the same charge.

## Privacy and accounting

The savings term is fixed given the public bank, policy and prior private
transcript. Its candidate-specific offset cancels when comparing neighbors.
Calibrate the exponential mechanism with the maximum existing **gain
sensitivity** bound among eligible candidates. The ratio selector divided
the gain bound by each candidate's total round charge, which inflated the
shared bound. Preserve the original ratio selector when this option is
omitted. Hold the setting public and fixed for each run.

Retain the same SELECT charge, Gaussian measurement prices, global remaining
budget, warm start, annealing, model-size guard, and Private-PGM fitting.
The score changes selection odds. Actual charges still determine how much
budget is available later. The mechanism trace records the public bonus and
bounds. Raw scores stay internal.

## Adult pilot

Use the same 17-bin Adult encoding, age \(\theta=4\), \(\rho=0.01\), 179
mixed candidates, and paired algorithm seeds 10–14 as the prior study.
Fit \(\lambda\in\{0,0.005,0.02,0.05\}\), expressed in normalized L1 units.
These levels correspond to bonuses of 0, 0.5, 2, and 5 error percentage
points for saving a full nominal measurement budget. The upper levels are
deliberately strong enough to test whether selection responds. Reuse the
saved mixed ratio and marginals-only Blowfish runs as references.
Compare the additive arms to \(\lambda=0\) to isolate the effect of the bonus.

Report weighted-count and discounted age-only selections, share of adaptive
rounds selecting a discounted query, savings versus same-query standard DP
in ordinary rounds, terminal selections, and total adaptive rounds. Report
the mean original three-way L1 overall and on age-containing tables, along
with paired differences across the five seeds. Keep the seed-level outcomes
and report the intervals as exploratory. An increase in round count can
reflect both cheaper selections and different annealing decisions.

Run from the repository root with the study's Python environment and a
dedicated JAX cache:

~~~text
python -B -m experiment.studies.archive.age_adaptive_graph_queries.run --arm blowfish_mixed --rho 0.01 --selection-bonus 0 0.005 0.02 0.05
python -B -m experiment.studies.archive.age_adaptive_graph_queries.analyze_bonus
~~~

## Pilot results

All 20 new fits spent the full \(\rho=0.01\). Savings are the average
ordinary-round cost difference relative to measuring the same selected
queries at the same noise under standard DP, expressed as a share of the
run budget. Error columns are mean normalized L1 as a percentage of row
count. The selection counts pool the adaptive rounds across five seeds.

| \(\lambda\) | Discounted selections | Policy savings | All 364 tables | 78 with age |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1 / 50 | 0.60% | 23.65% | 29.66% |
| 0.005 | 1 / 56 | 0.48% | 22.67% | 29.40% |
| 0.02 | 20 / 59 | 22.75% | 24.24% | 28.49% |
| 0.05 | 31 / 42 | 28.70% | 29.78% | 36.85% |

At \(\lambda=0.02\), all five seeds selected more discounted queries than
their gain-only runs. The mean overall error was 0.59 percentage points
higher, with an exploratory paired 95% interval from −2.48 to +3.67
points. At \(\lambda=0.05\), the corresponding change was +6.13 points
with an interval from +2.71 to +9.55. Eighteen of the 31 discounted
selections at that setting repeated a query already measured in the same
run. The prior marginals-only Blowfish control averaged 21.82% overall and
27.95% on age-containing tables.

[Sweep figure](../../experiment/studies/archive/age_adaptive_graph_queries/analysis/theta-4/selection_bonus/lambda_sweep.png) ·
[Paired outcomes](../../experiment/studies/archive/age_adaptive_graph_queries/analysis/theta-4/selection_bonus/paired.csv)

[Graph-derived query plan](ADAPTIVE_AIM_GRAPH_DERIVED_QUERIES_PLAN.md) ·
[Additive selector and accountant](../../experiment/mechanism/graph_query_aim.py)
