"""The two accuracy metrics used by the experiment.

``workload_error`` measures general cell-level accuracy over every three-way
marginal. ``range_by_stratum`` measures interval-count error on ordered
attributes and groups intervals by width.

Both compare the fitted model directly with the real data. Synthetic records
are not sampled, so sampling error does not obscure the mechanism comparison.
"""
import numpy as np

from experiment.evaluation.results import RANGE_STRATA
from experiment.mechanism import pgm

# Range-query axes come from the encoding, independently of the privacy policy.
# Categorical axes are excluded because an interval on them has no meaning.

def workload_error(true, est, dom):
    """Mean L1 error over all 3-way marginals, normalised by n."""
    e = [np.abs(true.marginal(clique) - pgm.project(est, clique, dom)).sum()
         / true.total for clique in dom.three_way()]
    return float(np.mean(e))


def range_errors(true, est, attribute, dom):
    """L1 error of every interval on an attribute, with its width.

    Error of [lo, hi) is |D[hi] - D[lo]| where D is the cumulative difference,
    so all k(k+1)/2 intervals come out of one cumsum.
    """
    clique = (attribute,)
    d = np.concatenate([[0.0], np.cumsum(
        pgm.project(est, clique, dom) - true.marginal(clique))])
    lo, hi = np.triu_indices(len(d), k=1)
    return np.abs(d[hi] - d[lo]), hi - lo


def range_by_stratum(true, est, attribute, dom):
    """Mean interval error, bucketed by interval width."""
    err, w = range_errors(true, est, attribute, dom)
    out = {}
    for name, lo, hi in RANGE_STRATA:
        m = (w >= lo) & (w <= hi)
        if m.any():
            out[name] = float(err[m].mean())
    return out
