# Handoff: Adult adaptive AIM with a sensitivity-based budget discount

Date: 2026-11-11  
Repository: C:/Users/Gautham/Workspace/blowfish/blowfish-aim-adult  
Status: design handoff only. The new arm has not been implemented or run.

## 1. User objective and authorization

The user wants to convert some of Blowfish's measurement advantage into saved
privacy budget, keep that budget in adaptive AIM's global ledger, and allow
later measurements or refinement to use it.

The current scope is Adult only, with the existing age theta=1 policy. The
benchmark remains the existing standard-DP adaptive AIM arm.

The user explicitly does not want the discount calculated from range error,
partition error, observed fitted errors, or another policy-specific evaluation
workload. They are willing to investigate a sensitivity-based heuristic even
though the DP and Blowfish arms measure different coordinates.

The latest request authorizes creating this handoff. Earlier instructions said
not to implement or run the new arm yet. Wait for a subsequent instruction to
build/run it. Do not treat this file as execution authorization.

Once implementation is authorized, the detailed defaults below provide a
concrete starting specification. Distinguish the main direction discussed with
the user from the implementation defaults introduced here to resolve details.

## 2. Main proposed arm

Suggested arm ID: `threshold_graph_sensitivity_discount`  
Suggested display label: `Blowfish + sensitivity discount`

Use ordinary Blowfish's current graph transform and full adaptive AIM, but reduce
the actual Gaussian measurement budget on age-containing marginals according
to the squared ratio of measurement sensitivities.

Do not label this arm "accuracy matched." It matches raw Gaussian variance per
measured coordinate when the uncapped full discount applies. Original count
accuracy and final fitted-model accuracy remain empirical questions.

Suggested optional arm ID: `threshold_graph_sensitivity_discount_half`.
The assistant suggested this conservative variant; the user has not separately
selected it. Keep it optional rather than silently making a fourth arm mandatory.

## 3. Exact pricing rule

For a candidate marginal C, define:

- `b`: the nominal measurement budget that the current AIM schedule proposes.
  This is a local reference amount at this round, not the budget spent by a
  particular round in a separate standard-DP execution.
- `Delta_DP = sqrt(2)`: the existing bounded-replacement sensitivity of
  standard DP's direct histogram measurement.
- `Delta_BF(C) = graph.sensitivity`: the exact L2 sensitivity of the actual
  Blowfish transform for that marginal.
- `r(C) = Delta_BF(C)^2 / Delta_DP^2`.
- `f(C) = min(1, r(C))` if C contains age; otherwise `f(C) = 1`.

Primary arm:

```text
actual_measure_rho(C) = b * f(C)
saved_against_nominal(C) = b - actual_measure_rho(C)
```

The age gate is a proposed scope default consistent with the latest discussion:
only change allocation on age-containing marginals in this experiment. Keep
ordinary Blowfish measurements and nominal allocations for other marginals.
Do not switch non-age measurements to direct DP.

The cap makes the rule discount-only. If r > 1, spend b with the existing BF
transform, give no discount, and do not claim matched coordinate variance.
There is no direct-DP fallback in this arm.

For the optional partial-discount variant, bank half of the proposed saving:

```text
lambda = 1.0  # primary arm
lambda = 0.5  # optional partial-discount arm
lambda = 0.0  # useful validation: ordinary BF behavior

applied_fraction(C) = 1 - lambda * (1 - f(C))
actual_measure_rho(C) = b * applied_fraction(C)
```

Do not confuse half the saving with half the measurement budget.

For age alone at theta=1, Delta_BF=1 and Delta_DP=sqrt(2):

| Variant | Actual budget relative to b | Saved relative to b |
|---|---:|---:|
| Ordinary Blowfish / lambda=0 | 1.00 | 0.00 |
| Optional partial discount / lambda=0.5 | 0.75 | 0.25 |
| Primary full discount / lambda=1 | 0.50 | 0.50 |

Calculate each age-containing joint marginal's own sensitivity. Do not assign
0.5 to every marginal that contains age.

If a future policy produces zero sensitivity, handle its public/invariant
release explicitly rather than dividing by zero. This is not expected for the
current nontrivial connected marginal graphs.

## 4. What is measured and how noise is calibrated

Preserve the existing matrices and their normalization:

```text
P_G = graph.P_G
Q_G = P_G.T @ inverse(P_G @ P_G.T)
measurement = Q_G @ marginal_counts + independent Gaussian noise
actual_stddev = Delta_BF(C) / sqrt(2 * actual_measure_rho(C))
```

The repository's `aim.noisy` expects the sensitivity-normalized noise scale:

```text
scale = 1 / sqrt(2 * actual_measure_rho(C))
values = aim.noisy(true.marginal(C), scale, rng, graph, "bounded")
stddev = scale * graph.sensitivity
```

Do not multiply by sensitivity twice. Pass the actual coordinate standard
deviation to the PGM measurement state. Fit in the same transformed coordinates
through `pgm.PolicyQuery`.

When lambda=1, r<=1, C contains age, and the round is not the terminal exception:

```text
actual_stddev^2
  = Delta_BF(C)^2 / (2 * b * r(C))
  = Delta_DP^2 / (2 * b)
```

This equals DP's noise variance per direct-count coordinate at reference budget
b. The coordinates themselves differ, and their number can differ.

Freeze the current transform normalization. Scaling Q_G by an arbitrary
constant changes this cross-operator ratio and could manufacture an arbitrary
"discount." This rule is a heuristic tied to the specified representation,
not an invariant scalar benefit of a privacy policy.

Also, restricting discounts to age-containing marginals does not prove that
every numerical saving is attributable solely to theta=1: the ratio includes
the full marginal transform and policy geometry.

## 5. Accuracy interpretation and discarded alternatives

The proposed hypothesis is:

> Spending less on policy-aware age measurements may leave enough useful budget
> for later adaptive measurements to improve the final model.

It is not a claim of equal histogram, range, or three-way accuracy.

For the current path-shaped age transform, after exploiting the public total,
total reconstructed cell-noise variance equals direct DP's at the same budget.
At half that budget it is twice DP's; at 75% it is 4/3 of DP's. These are
pre-fitting linear-noise statements. PGM fitting and adaptive acquisition can
change the eventual utility comparison.

Previously discussed directions are not part of this arm:

- Range-error or partition-error propagation as the discount objective.
- The earlier fixed-round cell-MAE matching experiment.
- Total reconstructed variance matching, which gives no discount for this age
  transform.
- A separate per-attribute/per-protected-edge composition accountant ("option 1").
- New spectral summaries, a new transform optimizer, or different policy graphs.

The current BF implementation uses a Cartesian policy graph: a protected edge
changes one attribute at a time. Standard DP permits a whole-record replacement.
Retain that existing distinction and disclose it when comparing guarantees.
Do not claim that this experiment isolates only the age threshold from every
other difference between those neighbor relations.

## 6. Preserve the full adaptive AIM experiment

Base implementation: `experiment/mechanism/adaptive_aim.py`, not `aim.py`
or `budget_matched_aim.py`.

Preserve:

- Adult data and current public encoding: 32,561 rows, 14 attributes, 17 age bins.
  theta=1 means adjacent encoded bins, not necessarily one year.
- Bounded replacement and public total N.
- Threshold dictionary `{"age": 1}`; other coordinate graphs remain complete.
- All one-way and two-way candidates, plus three-way candidates with <=256 cells.
- The existing weighted target workload of all 364 three-way marginals.
- 32 MiB maximum model-size guard and its gradual growth.
- `iters=1000` for intermediate fits and final refinement at `iters*5`.
- Private selection, adaptive precision/annealing, repeated measurements,
  and no fixed cap on the number of adaptive rounds.
- A single scalar global zCDP ledger with ordinary sequential composition.

Initial schedule:

```text
T = 16 * number_of_attributes = 224
nominal_select_rho = 0.10 * total_rho / T
nominal_measure_rho = 0.90 * total_rho / T
```

T initializes precision; it is not a required or maximum number of rounds.

### Warm start

Measure every one-way marginal. Discount the age one-way according to the
chosen lambda; other one-ways retain their nominal BF budgets. Sum actual
measurement charges to obtain warm spending. There is no private selection
charge for this fixed warm-start list.

For the primary arm, the initial age saving is:

```text
0.5 * 0.90 * total_rho / 224
= approximately 0.00200893 * total_rho
= approximately 0.200893% of the entire budget
```

Do not describe 50% of one age measurement as 50% of the whole experiment.
Later age-containing selections, including repeated age measurements, can
produce further savings.

### Ordinary adaptive rounds

1. Compute remaining budget from actual cumulative charges.
2. Determine whether this is an ordinary or terminal round using the convention
   below.
3. For every feasible candidate C, calculate its prospective actual measurement
   budget and actual Gaussian noise.
4. Use that actual noise in the existing SELECT quality score. Preserve the
   score's existing weights and raw count-space residual.
5. Spend the SELECT budget without a sensitivity discount.
6. Measure the selected candidate with its actual discounted measurement budget.
7. Pool repeated measurements by inverse variance and refit PGM.
8. Use actual measurement noise in the annealing comparison.
9. Charge SELECT plus the actual measurement budget to the global ledger.
   The nominal-minus-actual difference remains unspent; do not add it as a
   second credit or spend the nominal amount and forget to refund it.

The score penalty for a BF candidate remains the current implementation's:

```text
expected_cell_l1(C)
  = sqrt(2/pi) * actual_stddev(C) * graph.penalty
score(C)
  = weight(C) * (count_space_L1_residual(C) - expected_cell_l1(C))
```

This existing AIM penalty is not the formula used to calculate the discount.
It is based on raw graph reconstruction, including the current anchor convention;
do not silently substitute a new public-total-adjusted penalty in this study.

Selection continues to use:

```text
epsilon_select = sqrt(8 * select_rho)
score_sensitivity = 2 * max(weight(C) for C in allowed_candidates)
```

When the fitted selected marginal's count-space L1 change is at most its actual
expected noise, multiply both nominal SELECT and nominal MEASURE budgets by 4
for the next round. This preserves doubling epsilon and halving noise scale
at a fixed candidate discount. Do not anneal on the old undiscounted noise.

Repeated releases must use `adaptive_aim.merge` or equivalent inverse-variance
pooling. The equal-base-noise assumption in `aim.Measurement.add` is unsuitable
for adaptive unequal-precision observations.

### Model capacity default

The old implementation uses prospective spend to grow the model limit. With
candidate-specific costs, use prospective actual spend for each candidate:

```text
candidate_projected_spend = spent + select_rho + actual_measure_rho(C)
candidate_limit_mib = 32 * min(candidate_projected_spend / total_rho, 1)
```

Preserve the existing allowance for marginals already supported by the fitted
model; otherwise apply the existing ModelGuard size check using that candidate's
limit. Log the selected candidate's limit. This is a proposed implementation
default, not a separately tested result. It recovers the old rule when lambda=0.

### Terminal-round default

Preserve the baseline's conservative transition:

```text
terminal = remaining <= 2 * (nominal_select_rho + nominal_measure_rho)
```

For an ordinary round this ensures every candidate can be funded because its
actual measurement cost is no greater than the nominal cost.

In a terminal round:

```text
select_rho = 0.10 * remaining
actual_measure_rho(C) = 0.90 * remaining  # every candidate
```

Use these actual terminal costs/noises in scoring and fitting. Apply no further
discount to terminal spending. Record `discount_applied=false`,
`saved_against_nominal=0`, and that this is the terminal-remainder convention.
The final measurement consumes the remainder as improved precision.

This convention is a proposed implementation default made explicit in this
handoff. It prevents a discounted final release from leaving an unexplained
balance or a long sequence of shrinking tail allocations. Do not merely set
`rho_used=total_rho` if actual charges do not add to that amount.

The terminal rule can spend savings on final precision rather than additional
rounds. More rounds are possible, not guaranteed. A different stopping policy
would be an additional experimental change and must be documented separately.

## 7. Implementation locations and existing artifacts

Verified read-only on 2026-11-11:

| Path | Purpose |
|---|---|
| `experiment/mechanism/adaptive_aim.py` | Existing full adaptive loop, final split, merge helper |
| `experiment/mechanism/policy.py` | Existing graph transform, exact sensitivity, penalty |
| `experiment/mechanism/aim.py` | Measurement container, Gaussian release, DP sensitivity |
| `experiment/mechanism/pgm.py` | PolicyQuery and actual-standard-deviation fitting |
| `experiment/mechanism/model_guard.py` | Existing model-capacity check |
| `experiment/studies/archive/age_adaptive_aim/run.py` | Existing grid, runner, metadata and resume checks |
| `experiment/studies/archive/age_adaptive_aim/analyze.py` | Existing ledger validation and line-figure style |
| `experiment/studies/archive/age_threshold_graph_only/run.py` | Reused Adult loading/evaluation entry points |
| `experiment/mechanism/budget_matched_aim.py` | Earlier fixed-round cell-MAE matcher; different arm |
| `experiment/studies/archive/age_threshold_budget_match/README.md` | Explains that earlier, different study |

Existing adaptive controls are saved at:

- `experiment/studies/archive/age_adaptive_aim/results/adult.json`
- `experiment/studies/archive/age_adaptive_aim/results/cases/`
- `experiment/studies/archive/age_adaptive_aim/analysis/adult-adaptive-aim.png`
- `experiment/studies/archive/age_adaptive_aim/analysis/adult-adaptive-aim.pdf`
- `experiment/studies/archive/age_adaptive_aim/analysis/paired_contrasts.csv`

The aggregate currently contains 30 runs: two arms, three budgets, five seeds.
Its dataset hash and all recorded source hashes matched current files during
this handoff's read-only verification. Recheck before later reuse.

Suggested new locations, not created by this handoff:

- `experiment/mechanism/sensitivity_discount_aim.py`
- `experiment/studies/archive/age_adaptive_sensitivity_discount/README.md`
- `experiment/studies/archive/age_adaptive_sensitivity_discount/run.py`
- `experiment/studies/archive/age_adaptive_sensitivity_discount/analyze.py`
- Study-local `results/` and `analysis/` directories.

Prefer isolating the experimental arm so the saved controls' source provenance
remains valid. Do not overwrite the previous results or rewrite their recorded
hashes. If baseline code is changed, explicitly validate/reproduce the affected
controls instead of treating them as automatically comparable.

Working-tree status could not be obtained: both ordinary and explicit-worktree
Git status commands reported "this operation must be run in a work tree."
No Git configuration was changed. Preserve unrelated files; do not infer a
clean working tree from this note.

## 8. Proposed comparison and execution sequence

No commands in this section were run as part of the handoff.

Primary three-arm comparison:

1. Existing standard DP: `standard_dp`.
2. Existing ordinary BF: `threshold_graph`.
3. New full sensitivity-discount BF arm.

The lambda=0.5 arm is an optional robustness comparison. It should not replace
either existing control or become a requirement without the user choosing it.

Reuse the existing grid unless the user changes scope:

```text
dataset: Adult
total_rho: [0.0025, 0.01, 0.04]
algorithm_seed: [10, 11, 12, 13, 14]
```

Use rho=0.01, seed=10 for an implementation pilot after execution is authorized.
A pilot is a correctness/resource check, not evidence for choosing the best
discount based on its final error. Keep discount settings fixed before the
comparison sweep.

Run serially initially, inspect measured memory use, and use separate
BLOWFISH_JAX_CACHE directories for any independent workers. Reuse the existing
Windows interpreter `.venv/Scripts/python.exe` and module invocation pattern.
Do not start the old full-sweep runner when intending to run only the new arm.

A new runner should support small explicit modes such as `--check`,
`--pilot`, and `--budget-index`; these are proposed interfaces, not commands
known to exist yet.

## 9. Required diagnostics and provenance

Write per-measurement warm-start records, not only a single warm total.

For every measurement or adaptive round, record at least:

- Arm, lambda, candidate/clique, phase, round number, and terminal flag.
- Nominal reference measurement rho, DP reference sensitivity, BF sensitivity.
- Raw squared sensitivity ratio, capped fraction, applied fraction, age eligibility.
- Whether a discount was actually applied and its nominal-minus-actual saving.
- Actual SELECT rho, actual MEASURE rho, cumulative actual spend, remaining rho.
- Actual Gaussian coordinate standard deviation and coordinate count.
- Existing expected-cell-L1 penalty, model change, annealing flag, candidate count,
  selected model-size allowance, and actual model size.
- Repeated measurement count and enough information to check variance pooling.

Store dataset hash, public encoding/domain, policy, transform/source hashes,
settings, grid, environment, and terminal/capacity conventions. Identify imported
controls and their original provenance separately from new-arm source hashes.

Total "saved against nominal" is descriptive along the new arm's own trajectory.
It is not total unused budget at completion, and it is not a causal estimate of
saving relative to the different sequence chosen by the DP control.

## 10. Validation required before a full run

After implementation/execution authorization, test meaningful invariants:

1. Age one-way pricing gives 0.5 at lambda=1 and 0.75 at lambda=0.5;
   non-age marginals have fraction 1.
2. Other age-containing candidates use their own graph sensitivities.
3. Ratios above 1 produce no discount and no claim of matched coordinate variance.
4. Gaussian variance equals Delta_BF^2/(2*actual_rho); uncapped full discounts
   match DP's reference coordinate variance.
5. Warm, ordinary, and terminal charges sum correctly; cumulative charges never
   exceed total_rho, and final actual charges consume it within tolerance.
6. No savings are double-credited. Selection costs are never silently discounted.
7. SELECT penalties and annealing thresholds use actual candidate/selected noise.
8. Repeated unequal-variance measurements are pooled correctly.
9. lambda=0 recovers ordinary BF's budgets, scheduling, and seeded behavior
   within the established numerical reproducibility tolerance.
10. The mechanism does not import evaluation metrics or use true post-fit errors
    to choose a discount. Public candidate pricing itself uses no record values.
11. Source/dataset provenance is checked before resuming or importing controls.

Keep tests focused on the new accounting and adaptive behavior. Do not run a
full suite or sweep merely to write this handoff.

## 11. Evaluation and figures

Retain the current fitted-model metrics:

- `three_way_all_l1`: principal final-workload comparison.
- `three_way_age_l1`: effect on age-containing three-way tables.
- `age_histogram_mae_records`: fine-age one-way accuracy.
- `age_range_mae_records` and `age_range_multi_bin_mae_records`: secondary
  diagnostic utility; neither determines the discount.
- Adaptive rounds, annealing events, discounted selections, saved-against-nominal
  charges, total actual spending, runtime, and peak memory.

Reuse the prior line-graph style: total rho on a log x-axis, lines for arm means,
light points for individual seeds, and distinct accessible arm styles.
Add the new arm to comparable error/round panels and provide a budget/measurement
diagnostic summary. Keep fitted model errors distinct from sampled-synthetic
record errors.

Report paired seed differences against both controls, with descriptive
uncertainty. Five seeds are five algorithm runs on one fixed dataset, not
independent datasets or hundreds of independent marginal replicates. Do not
declare equivalence merely because an interval contains zero.

No acceptable-error tolerance has been agreed with the user. Report tradeoffs
openly; do not invent a tolerance or label the heuristic accuracy-matched.
Changes in round counts also reflect selection, noise penalties, annealing,
capacity growth, and final-remainder behavior. They cannot all be attributed
solely to the amount of refunded budget.

## 12. Continuation checklist

- Read root and repository AGENTS.md and any newer descendant instructions.
- Use experimental-design and scientific-critical-thinking for design work;
  use statistical-analysis and scientific-visualization when analyzing/plotting.
- Explain decisions briefly in conversation; the detailed specification is here.
- Confirm that a new user instruction authorizes implementation and/or execution.
- Use the primary full-discount arm and defaults above unless the user steers them.
  Keep the partial-discount variant explicitly optional.
- Preserve the current transforms, existing controls, and unrelated changes.
- Implement, validate the accountant and lambda=0 control, then pilot and sweep
  only to the extent authorized.
- Deliver comparable line graphs and an evidence-bounded interpretation.

## References

- [AIM paper](https://www.vldb.org/pvldb/vol15/p2599-mckenna.pdf), Algorithms 2-4,
  and [upstream implementation](https://github.com/ryan112358/mbi/blob/master/mechanisms/aim.py).
  The existing local study adapts their schedule to bounded replacement.
- [Bun and Steinke, concentrated differential privacy](https://arxiv.org/pdf/1605.02065):
  Gaussian calibration and composition. This supports privacy accounting, not
  cross-operator equality of final utility.
- [Li and Miklau, matrix-mechanism error](https://arxiv.org/pdf/1202.3399):
  measurement strategy/reconstruction affects utility beyond sensitivity alone.
- The latest conversation defines this new heuristic. Earlier range-budget
  derivations and the fixed-round cell-MAE matcher are historical context only.
