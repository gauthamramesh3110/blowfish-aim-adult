"""How close is the fitted joint to the real one?

Two metrics, and deliberately only two.

  workload error   mean L1 over the 3-way workload, normalised by n.  AIM's
                   own metric (McKenna et al., VLDB 2022), same 3-way workload.
  range error      L1 error of every interval on an ordinal attribute,
                   bucketed by interval width.  Range queries under threshold
                   policies are the motivating workload of the Blowfish Design
                   paper (Haney, Machanavajjhala, Ding, 2015).

The first is what the policy is expected to cost, the second what it buys.
Neither is invented here: AIM supplies the cell-level metric and has none that
can express what a threshold policy changes, so the range benchmark comes from
the Blowfish line the transform itself is taken from.

The range metric is stratified by width and never pooled.  The policy is worse
on narrow intervals and better on wide ones, so a single pooled average lets
the two cancel and reports nothing.  That sign flip, within one metric, is the
whole finding -- which is why no third metric is needed to establish it.

Nothing samples records.  Drawing n records from the *true* distribution already
costs 3-way L1 0.078 on Adult's fourteen attributes, roughly 40% of what the DP
mechanism loses at the top of the budget range -- so metrics on sampled records
would spend much of their range measuring the sampler.
`MarkovRandomField.synthetic_data` is there
if synthetic records are wanted, it just is not what we score.

Both arguments to every metric are *projectables* -- the true mbi Dataset and
the fitted model -- and `pgm.marginal` reads either.  Neither is a joint, so
these metrics do not care how many attributes there are.
"""
import numpy as np

from pgm import marginal, total

# Which axes a range query can be asked of, and the 3-way workload, both come
# from the schema now -- `schema.ordinal_axes` is the threshold-policy axes, the
# only ones with a notion of "nearby" for an interval to sum over.  Categorical
# axes are excluded because an interval on them would mean nothing.

# interval widths, in domain steps, for bucketing range-query error.  The wider
# bands are empty for the short axes -- capital.gain is 9 values, so it has no
# interval wider than 8 -- and `range_by_stratum` drops bands it cannot fill.
BANDS = [("1-2", 1, 2), ("3-5", 3, 5), ("6-10", 6, 10),
         ("11-20", 11, 20), (">20", 21, 10 ** 9)]

# The true marginals are the same in all 100 runs of a sweep, and at fourteen
# attributes there are 364 of them in the workload alone.  Memoised against the
# identity of the dataset, holding a strong reference so the identity cannot be
# recycled under us.  Nothing here is a privacy question: this is the scoring
# side, which sees ground truth by construction.
_MEMO = {"key": None, "marg": {}}


def _true(true, S, sch):
    key = (id(true), sch)
    if _MEMO["key"] != key:
        _MEMO.update(key=key, marg={}, data=true)   # `data` pins the identity
    if S not in _MEMO["marg"]:
        _MEMO["marg"][S] = marginal(true, S, sch)
    return _MEMO["marg"][S]


def workload_error(true, est, sch):
    """Mean L1 error over all 3-way marginals, normalised by n."""
    n = total(true)
    e = [np.abs(_true(true, S, sch) - marginal(est, S, sch)).sum() / n
         for S in sch.three_way()]
    return float(np.mean(e))


def range_errors(true, est, axis, sch):
    """L1 error of every interval on `axis`, with each interval's width.

    Error of [lo, hi) is |D[hi] - D[lo]| where D is the cumulative difference,
    so all k(k+1)/2 intervals come out of one cumsum.
    """
    d = np.concatenate([[0.0], np.cumsum(marginal(est, (axis,), sch)
                                         - _true(true, (axis,), sch))])
    lo, hi = np.triu_indices(len(d), k=1)
    return np.abs(d[hi] - d[lo]), hi - lo


def range_by_stratum(true, est, axis, sch):
    """Mean interval error, bucketed by interval width."""
    err, w = range_errors(true, est, axis, sch)
    out = {}
    for name, lo, hi in BANDS:
        m = (w >= lo) & (w <= hi)
        if m.any():
            out[name] = float(err[m].mean())
    return out


def range_by_width(true, est, axis, sch):
    """Mean interval error at *every* width, unbucketed.

    The theta sweep has to compare the same curve against several thetas, and a
    band that is fixed in absolute width means something different at each one --
    which is why the crossover location could not previously be checked against
    theta at all (spec section 11).  Storing the curve and bucketing at analysis
    time removes the choice of banding from the measurement.

    Small: one entry per width, so 72 numbers for `age`.
    """
    err, w = range_errors(true, est, axis, sch)
    return {int(width): float(err[w == width].mean())
            for width in np.unique(w)}


# Bands in units of the axis's own theta.  `(theta, 2*theta]` is the first band
# the transform is expected to win, because an interval wider than theta spans
# more than one protected step.
REL_BANDS = [("<=t/2", 0.0, 0.5), ("t/2-t", 0.5, 1.0), ("t-2t", 1.0, 2.0),
             ("2t-4t", 2.0, 4.0), (">4t", 4.0, float("inf"))]


def bucket_relative(curve, theta):
    """A width curve -> mean error per theta-relative band.

    `curve` maps width -> mean error, as `range_by_width` returns.  Each width
    carries equal weight within a band, matching how `range_by_stratum` averages
    over intervals of similar width.
    """
    out = {}
    for name, lo, hi in REL_BANDS:
        vals = [e for wd, e in curve.items() if lo < wd / theta <= hi]
        if vals:
            out[name] = float(np.mean(vals))
    return out
