"""Score a completed model on the mixed cell and range workloads.

``E_C`` is the mean normalized L1 over every three-way marginal. ``E_R`` is
the mean, over the range tables, of the mean normalized L1 over every
combination of contiguous intervals on the table's ordered attributes. With
two ordered attributes these are rectangle queries. Ground truth is used only
here, after fitting.
"""
import numpy as np

from experiment.mechanism import projection, range_workload

STRATA = (("1-2", 1, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11-20", 11, 20), (">20", 21, 10**9))
AREA_STRATA = (("1", 1, 1), ("2-4", 2, 4), ("5-16", 5, 16), ("17-64", 17, 64),
               ("65-256", 65, 256), (">256", 257, 10**9))


def _by(errors, sizes, strata):
    return {name: float(errors[(sizes >= a) & (sizes <= b)].mean())
            for name, a, b in strata if ((sizes >= a) & (sizes <= b)).any()}


def evaluate_ranges(true, model, domain, range_attributes, range_tables):
    projector = projection.Projector(model, domain)
    total = float(true.total)
    cells = [float(np.abs(projector(cl) - true.marginal(cl)).sum() / total)
             for cl in domain.three_way()]
    tables, rect_errors, rect_areas = [], [], []
    for clique in map(tuple, range_tables):
        axes = tuple(i for i, attr in enumerate(clique) if attr in range_attributes)
        difference = projector(clique) - true.marginal(clique)
        row = dict(clique=list(clique),
                   range_l1=range_workload.l1(difference, axes) / total,
                   cell_l1=float(np.abs(difference).sum() / total))
        if len(axes) == len(clique) == 2:
            errors = np.abs(range_workload.view(difference, axes)).ravel()
            widths = [np.subtract(*reversed(range_workload.intervals(difference.shape[a])))
                      for a in axes]
            areas = np.multiply.outer(*widths).ravel()
            row["rectangle_mae_records"] = float(errors.mean())
            rect_errors.append(errors)
            rect_areas.append(areas)
        tables.append(row)

    one_way = {}
    for attr in range_attributes:
        difference = projector((attr,)).ravel() - true.marginal((attr,)).ravel()
        errors = np.abs(range_workload.view(difference, 0))
        lo, hi = range_workload.intervals(len(difference))
        one_way[attr] = dict(mae_records=float(errors.mean()),
                             by_width=_by(errors, hi - lo, STRATA))

    result = dict(
        cell_error=float(np.mean(cells)),
        range_error=float(np.mean([row["range_l1"] for row in tables])),
        range_table_cell_error=float(np.mean([row["cell_l1"] for row in tables])),
        one_way_range=one_way,
        tables=tables,
    )
    if rect_errors:
        errors, areas = np.concatenate(rect_errors), np.concatenate(rect_areas)
        result["rectangle_mae_records"] = float(errors.mean())
        result["rectangle_mae_by_area"] = _by(errors, areas, AREA_STRATA)
    return result


def evaluate(true, model, domain, attribute):
    """Workload-frontier metrics: age intervals crossed with three-way age tables."""
    tables = [cl for cl in domain.three_way() if attribute in cl]
    result = evaluate_ranges(true, model, domain, (attribute,), tables)
    one_way = result["one_way_range"][attribute]
    projector = projection.Projector(model, domain)
    histogram = np.abs(projector((attribute,)).ravel() - true.marginal((attribute,)).ravel())
    return dict(
        cell_error=result["cell_error"],
        range_error=result["range_error"],
        attribute_cell_error=result["range_table_cell_error"],
        range_mae_records=one_way["mae_records"],
        range_mae_by_width=one_way["by_width"],
        histogram_mae_records=float(histogram.mean()),
        tables=result["tables"],
    )
