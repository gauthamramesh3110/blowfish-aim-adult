# Workload frontier: range and cell accuracy under a shared workload

**Status:** pre-registered on 2026-11-24, before any fit. Changes made after
fitting starts are listed under [Deviations](#deviations).

## Question

When standard-DP AIM and Blowfish AIM are both told to optimise the same
mixture of age-range queries and cell queries, does Blowfish reach a better
trade-off between range error and three-way cell error?

## Rationale

Under the Blowfish measurement, reconstructed noise in cell space has
covariance `s² L`, where `L` is the policy graph Laplacian. A linear query
`q` therefore has noise variance proportional to its Dirichlet energy,
`Σ_edges (q_u − q_v)²`. Standard DP gives variance proportional to `Σ q_k²`.
At age θ=1 on 17 bins:

- a single age cell costs about the same under both (ratio 1.06);
- a width-8 range costs about a quarter (ratio 0.24).

Earlier studies used three-way cells for selection and as the headline score,
which is the query type with no discount. Standard-DP AIM was never asked to
answer ranges, so its range error is an unfair reference. This study gives
both arms the same mixed objective and traces each arm's frontier.

## Data, encoding, and neighbours

- Adult, 32,561 rows, 14 attributes, with the encodings from
  `policy_comparison/adult/encoding.py`.
- Age uses 17 encoded bins: 15–17, 18–19, 20–24, then five-year bins up to
  90–94. This is the encoding of the archived adaptive study.
- Bounded neighbours with a public row count.
- **Standard DP** protects replacement of one whole record.
- **Blowfish** uses the Cartesian product policy. Age has a threshold graph
  with θ=1 encoded bin, and every other attribute has a complete graph. θ is
  fixed in advance on privacy grounds, so adjacent age bins (about five years)
  are protected. It is not tuned for utility.
- The guarantees differ. Equal ρ gives comparable accounting under each stated
  neighbour relation, not identical protection.

## Workload

| Part | Tables | Query per table | Table error |
|---|---|---|---|
| Cell, `C` | All 364 three-way marginals | Every cell | `Σ |err| / N` |
| Range, `R` | The 78 three-way marginals containing age | Each of the 153 contiguous age intervals × each cell of the other two attributes | Mean over intervals of `Σ |err| / N` |

`E_C` and `E_R` are the means over each part's tables. The mixed objective is

```
E_α = α · E_R + (1 − α) · E_C,   α ∈ {0, 0.25, 0.5, 0.75, 1}.
```

## Mechanism

Both arms run the archived adaptive AIM schedule unchanged. That covers the
warm start of all one-way marginals, the horizon `T = 16d`, a 90% measurement
share, annealing, the terminal round, inverse-variance pooling of repeats,
the 32 MiB model guard, and 1,000 fitting iterations per round plus 5,000 at
the end. Candidates are all one-way and two-way marginals, plus three-way
marginals with at most 256 cells. Standard DP measures direct counts with
sensitivity √2. Blowfish measures the graph transform with its exact L2
sensitivity.

**Only the selection score changes.** For candidate `r`:

```
score(r) = (1 − α) · wC(r) · [resC(r) − penC(r)]
         +      α  · wR(r) · [resR(r) − penR(r)]
```

- `wC(r) = Σ_{s∈C} |r ∩ s|` is AIM's overlap weight, as before.
- `wR(r) = (364/78) · Σ_{s∈R} |r ∩ s|`. The factor puts both parts on the
  per-table scale of `E_α`.
- `resC(r)` is the L1 distance between the true and model marginal on `r`.
- `resR(r)` is the same difference viewed through the range operator: if `r`
  contains age, the mean over the 153 intervals of the L1 of each interval
  slice; otherwise the cells of `r`.
- `pen(r)` is the expected L1 of the reconstructed measurement noise in the
  same view: `√(2/π) · stddev · Σ_rows √(qᵀ Σ q) / n_intervals`. Here
  `Σ = I` for standard DP and `Σ = L` for Blowfish. In the cell view this is
  the existing penalty.

**Privacy of the score.** Under bounded replacement, one record moves from
cell `u` to cell `v` of `r`. The cell residual changes by at most 2. In the
range view each interval's slice changes in at most two coordinates, each by
at most 1, so each slice's L1 changes by at most 2, and so does their mean. The
score's sensitivity is therefore at most `2 · max_r [(1 − α) wC(r) + α wR(r)]`
over the eligible candidates. The penalties and weights are public. Selection
cost stays `ε²/8`.

At α=0 the score is exactly the archived adaptive AIM score. This gives a
regression check against the saved archived fits.

Annealing still compares the change in the selected marginal's cells with
its expected cell noise. It is a schedule heuristic and is the same for both
arms.

## Grid

```
2 arms × 5 α × 3 ρ (0.0025, 0.01, 0.04) × 5 seeds (10–14) = 150 fits
```

Seeds are matched across arms and α. The fits at ρ=0.01 run first.

## Outcomes

Every outcome is computed on the fitted model. No synthetic records are
sampled.

- **Primary:** `E_R` and `E_C`, and their combination `E_α` at the run's own α.
- **Secondary:**
  - 1-D age-range MAE in records, overall and by width;
  - cell L1 on the 78 age tables;
  - the share of measurement budget spent on age-containing marginals;
  - the number of distinct age-containing marginals selected;
  - adaptive rounds.

## Hypotheses and analysis

`D(α)` is the paired difference, Blowfish minus standard DP, in `E_α` for the
same seed, α, and ρ.

- **H1 (primary, ρ=0.01).** Blowfish's advantage grows with α. For each seed,
  fit the least-squares slope of `D` against α over the five α values. Then
  report the mean of the five slopes with a two-sided 95% t interval.
  - *Supported* if the interval lies below zero.
  - *Falsified* if the interval lies above zero.
  - *Inconclusive* otherwise.
- **H2.** At α=0, Blowfish gives no improvement in `E_C`. The archived study
  found it 2–5% worse.
- **H3 (frontier).** For each ρ, plot each arm's mean `(E_R, E_C)` at each α.
  Count the standard-DP points for which some Blowfish point is lower on both
  errors. This count is descriptive.
- **Replication.** Repeat H1 at ρ=0.0025 and ρ=0.04 as secondary analyses.

All other intervals are paired, unadjusted 95% t intervals over five seeds.
They describe algorithmic randomness on this one dataset, not population
uncertainty.

**Interpretation rules, fixed in advance.**

- If H1 holds and some standard-DP points at α ≥ 0.5 are dominated, the
  policy improves both errors once range accuracy is required.
- If standard DP at high α matches Blowfish's `E_R` without a worse `E_C`, a
  workload-aware standard-DP baseline closes the gap. The archived range
  advantage was then mostly a baseline effect.

## Checks before the sweep

1. At α=0, the scores match the archived adaptive score exactly.
2. The range operator matches a brute-force interval sum.
3. At the cell view, the range penalty equals the existing penalty, for both
   standard DP and Blowfish.
4. A Monte Carlo check of the expected range-view noise L1 on one
   age-containing two-way marginal, for each arm.
5. The score sensitivity bound holds empirically on random neighbouring
   datasets.
6. One pilot pair at α=0, ρ=0.01, seed 10 reproduces the archived fitted
   metrics.

## Limitations

- One dataset, one ordered attribute in the range workload, one θ, and five
  seeds.
- The range workload weights all contiguous intervals equally.
- The two arms have different neighbour relations.

## Deviations

- **2026-11-24, sweep stopped at 88 of 150 fits.** ρ=0.01 is complete (50
  fits), ρ=0.0025 has 34 and ρ=0.04 has 4. The primary analysis at ρ=0.01 is
  unaffected. The replication budgets are incomplete. The study was stopped
  because the range workload was found to be mis-specified; see
  [RESULT.md](RESULT.md). Work continues in
  [`../rectangle_frontier/`](../rectangle_frontier/PROTOCOL.md).
