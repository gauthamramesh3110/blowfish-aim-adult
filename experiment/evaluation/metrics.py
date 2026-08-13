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

Nothing samples records.  Drawing 32,561 records from the *true* joint already
costs 3-way L1 0.142, roughly half what the DP mechanism loses at the top of
the budget range -- so metrics computed on sampled records would spend much of
their range measuring the sampler.  `MarkovRandomField.synthetic_data` is there
if synthetic records are wanted, it just is not what we score.

Both arguments to every metric are *projectables* -- the true mbi Dataset and
the fitted model -- and `pgm.marginal` reads either.  Neither is a joint, so
these metrics do not care how many attributes there are.
"""
import itertools

import numpy as np

from data import SIZES
from pgm import marginal, total

# The axes carrying a threshold policy: age, hours.per.week, education.num,
# fnlwgt, capital.gain, capital.loss.  Only these have a notion of "nearby" for
# a range query to sum over, and only these are what the transform is meant to
# help.  The eight categorical axes are excluded because an interval on them
# would mean nothing.
ORDINAL = [0, 1, 2, 5, 6, 7]
THREE_WAY = list(itertools.combinations(range(len(SIZES)), 3))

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
_MEMO = {"data": None, "marg": {}}


def _true(true, S):
    if _MEMO["data"] is not true:
        _MEMO.update(data=true, marg={})
    if S not in _MEMO["marg"]:
        _MEMO["marg"][S] = marginal(true, S)
    return _MEMO["marg"][S]


def workload_error(true, est):
    """Mean L1 error over all 3-way marginals, normalised by n."""
    n = total(true)
    e = [np.abs(_true(true, S) - marginal(est, S)).sum() / n
         for S in THREE_WAY]
    return float(np.mean(e))


def range_errors(true, est, axis):
    """L1 error of every interval on `axis`, with each interval's width.

    Error of [lo, hi) is |D[hi] - D[lo]| where D is the cumulative difference,
    so all k(k+1)/2 intervals come out of one cumsum.
    """
    d = np.concatenate([[0.0], np.cumsum(marginal(est, (axis,))
                                         - _true(true, (axis,)))])
    lo, hi = np.triu_indices(len(d), k=1)
    return np.abs(d[hi] - d[lo]), hi - lo


def range_by_stratum(true, est, axis):
    """Mean interval error, bucketed by interval width."""
    err, w = range_errors(true, est, axis)
    out = {}
    for name, lo, hi in BANDS:
        m = (w >= lo) & (w <= hi)
        if m.any():
            out[name] = float(err[m].mean())
    return out
