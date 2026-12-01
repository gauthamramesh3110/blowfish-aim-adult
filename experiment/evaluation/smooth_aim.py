"""Post-fit utility evaluation for full Adult smoothing AIM."""
import numpy as np


def evaluate(true, estimate, domain):
    errors = []
    age_errors = []
    tables = []
    for cl in domain.three_way():
        predicted = np.asarray(estimate(cl))
        if not np.all(np.isfinite(predicted)) or np.min(predicted) < -1e-5:
            raise ValueError('invalid fitted marginal')
        np.testing.assert_allclose(predicted.sum(), true.total, rtol=1e-6)
        error = float(np.abs(predicted - true.marginal(cl)).sum() / true.total)
        errors.append(error)
        if 'age' in cl:
            age_errors.append(error)
        tables.append(dict(clique=list(cl), cell_error=error))
    predicted = np.asarray(estimate(('age',))).ravel()
    difference = predicted - true.marginal(('age',)).ravel()
    cumulative = np.r_[0., np.cumsum(difference)]
    lo, hi = np.triu_indices(len(cumulative), k=1)
    ranges = cumulative[hi] - cumulative[lo]
    widths = hi - lo
    return dict(cell_error=float(np.mean(errors)), age_threeway_error=float(np.mean(age_errors)),
        age_cell_rmse=float(np.sqrt(np.mean(difference ** 2))),
        age_range_rmse=float(np.sqrt(np.mean(ranges ** 2))),
        age_range_mae=float(np.abs(ranges).mean()),
        age_range_mae_by_width={str(w): float(np.abs(ranges[widths == w]).mean())
                                for w in sorted(set(widths))},
        age_histogram=predicted.tolist(), tables=tables)


def records_projector(records, domain):
    def marginal(clique):
        axes = [domain.names.index(a) for a in clique]
        shape = domain.shape(clique)
        flat = np.ravel_multi_index(records[:, axes].T, shape)
        return np.bincount(flat, minlength=int(np.prod(shape))).reshape(shape)
    return marginal
