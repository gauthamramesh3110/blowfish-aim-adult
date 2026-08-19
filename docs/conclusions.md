# What the results mean

Conclusions drawn from `experiment-results.md`, which holds the readings, the
figures and the tables. Nothing here introduces a number that is not measured
there; every claim should be checkable against a row of that document.

The experiment is a 2x2 over the privacy definition (bounded, unbounded DP) and
what the mechanism releases (the marginal, or weights on the Blowfish policy
graph), at matched zCDP budget, on all fourteen attributes of Adult.

---

## 1. The transform trades cell accuracy for range accuracy, and the trade improved

Cells cost **1.05× under bounded DP and 1.15× under unbounded** on average, and
under bounded DP the cost reaches parity at the largest budget (1.00, and 3 of
25 paired bounded comparisons won across the sweep, where the five-attribute run
won 0 of 25). Range queries are better in **63% of bounded cells** and 27% of
unbounded ones, and on `age` under bounded DP the error at the widest band is
**0.28×** stock — a 3.6× improvement.

The mechanism is unchanged from the five-attribute experiment; what changed is
that a wider schema dilutes the transform's cost across many more marginals
while leaving its benefit concentrated where it always was.

## 2. The relaxation is worth something, and only bounded DP can spend it

This replicates and sharpens. Under bounded DP the policy wins 63% of range
cells; under unbounded DP, 27%. [results §5](experiment-results.md) gives the
reason without reference to any run: stock's cell error is `√2 × k` under
bounded and `1 × k` under unbounded, while the transform's own cost barely
moves between the two (`age`:
129.1 vs 126.5). **The transform is not better under bounded DP — the baseline
is worse.** A Blowfish policy excuses bounded DP from protecting substitutions
it would otherwise have to protect in one step; unbounded DP never charged full
price for substitutions, so there is nothing there to relax.

## 3. The cost belongs to the graph, not to the mechanism

New at this width, and the most actionable result here. Complete graphs are
**cheaper than stock** under bounded DP (0.85–0.94×); threshold graphs on long
axes cost ~1.25×; a partition on a large domain costs **2.23×**. `Δ₂` is a max
over edges, so a partition is pinned at 1.0 by its smallest block while its
penalty stays near `k` — it pays the transform's overhead and receives none of
its sensitivity reduction.

Two things follow. First, `native.country` should probably not be a partition.
Second, the general rule is not "the transform costs ~1.2×" but "**the transform
costs whatever the graph's `Δ₂ × penalty` says it costs**", and that is
computable from the policy alone, before spending any budget.

## 4. SELECT is the binding constraint, not the transform

24 of 91 candidates are ever measured; 63% of picks are purely categorical
against a 31% share of the candidate set; three categorical marginals are picked
in all 100 runs. The score is driven by cell-level L1 alone, so it cannot see
the range-query benefit even in principle, and at this width it has 91 ways to
ignore it instead of 10.

Everything [results §4](experiment-results.md) reports is therefore achieved
**from the 1-way warm start alone**, which measures all six ordinal axes
unconditionally. That is a lower
bound on what the transform can do, not an estimate of it.

## 5. What these results do not support

- **Not a claim that policy-aware AIM is better overall.** It is worse on cells
  in 22 of the 25 paired bounded comparisons and all 25 unbounded ones. The
  claim under test (spec §1) was "no worse on cells" and that half **fails**,
  though by less than before and not at all at `rho = 0.16` bounded.
- **Not a claim about downstream utility.** No TSTR, no classifier, no sampled
  records — everything is scored on the fitted model (spec §11).
- **Not a claim that the policy is well chosen.**
  [results §5](experiment-results.md) shows three of the fourteen graphs carry
  most of the cost, and [§6](experiment-results.md) shows SELECT never reaches
  most of the rest.
- **Not comparable in absolute terms to the archived five-attribute run.** The
  workload's size distribution changed; see [results §3](experiment-results.md).

## 6. Scope of these measurements

Five budgets, five seeds, one dataset, one policy, ten rounds, no budget
annealing. Ten rounds over 91 candidates means AIM measures 11% of the candidate
space, so the absolute errors are a floor on what a fully-paced AIM would
achieve. The 2×2 comparison holds rounds fixed across all four arms and is not
affected by that.

---

## Next steps

In the order they would change a conclusion.

1. **Restrict the transform to marginals touching an ordinal axis.** 36 of 105
   measured marginals are purely categorical, and
   [results §5](experiment-results.md) shows exactly what each costs.
   `pgm.fit` already mixes transformed and untransformed measurements, so this
   is a one-line change in `aim.run`. It should recover
   most of the [results §3](experiment-results.md) gap without touching the
   §4 benefit.
2. **Reconsider the partition graphs.** `native.country` costs 2.23× bounded for
   no range-query return, and its partition is also what discloses region of
   birth exactly under bounded DP (spec §10). A complete graph fixes both.
3. **Give SELECT a workload.** Weight candidates by workload relevance rather
   than uniformly, so the ordinal marginals the policy exists for can be chosen.
   This needs workloads of general linear queries, which is open in the AIM
   paper.
4. **Add AIM's budget annealing and `max_model_size` filter**, so `rounds` can
   rise past 10 without dividing the budget more ways or risking a junction-tree
   blowup. Only then are the absolute numbers comparable with published AIM.
5. **Score downstream utility and the inference gap.** Neither has been run.

