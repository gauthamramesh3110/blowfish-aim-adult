"""The two accuracy metrics used by the experiment.

``workload_error`` measures general cell-level accuracy over every three-way
marginal. ``range_by_stratum`` measures interval-count error on ordered
attributes and groups intervals by width.

Both compare the fitted model directly with the real data. Synthetic records
are not sampled, so sampling error does not obscure the mechanism comparison.
"""
import numpy as np

from pgm import marginal, total

# Range-query axes come from the encoding, independently of the privacy policy.
# Categorical axes are excluded because an interval on them has no meaning.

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


def _true(true, S, dom):
    key = (id(true), dom)
    if _MEMO["key"] != key:
        _MEMO.update(key=key, marg={}, data=true)   # `data` pins the identity
    if S not in _MEMO["marg"]:
        _MEMO["marg"][S] = marginal(true, S, dom)
    return _MEMO["marg"][S]


def workload_error(true, est, dom):
    """Mean L1 error over all 3-way marginals, normalised by n."""
    n = total(true)
    e = [np.abs(_true(true, S, dom) - marginal(est, S, dom)).sum() / n
         for S in dom.three_way()]
    return float(np.mean(e))


def range_errors(true, est, axis, dom):
    """L1 error of every interval on `axis`, with each interval's width.

    Error of [lo, hi) is |D[hi] - D[lo]| where D is the cumulative difference,
    so all k(k+1)/2 intervals come out of one cumsum.
    """
    d = np.concatenate([[0.0], np.cumsum(marginal(est, (axis,), dom)
                                         - _true(true, (axis,), dom))])
    lo, hi = np.triu_indices(len(d), k=1)
    return np.abs(d[hi] - d[lo]), hi - lo


def range_by_stratum(true, est, axis, dom):
    """Mean interval error, bucketed by interval width."""
    err, w = range_errors(true, est, axis, dom)
    out = {}
    for name, lo, hi in BANDS:
        m = (w >= lo) & (w <= hi)
        if m.any():
            out[name] = float(err[m].mean())
    return out
