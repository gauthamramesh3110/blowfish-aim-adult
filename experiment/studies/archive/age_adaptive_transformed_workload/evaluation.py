"""One age-gated evaluation workload shared by all three mechanisms."""

from functools import cache

import numpy as np

from experiment.mechanism import policy, projection


@cache
def axis_basis(size, radius):
    edges = np.asarray(policy.attribute_edges(size, radius), dtype=int).reshape(-1, 2)
    laplacian = np.zeros((size, size))
    for u, v in edges:
        laplacian[u, u] += 1
        laplacian[v, v] += 1
        laplacian[u, v] -= 1
        laplacian[v, u] -= 1
    eigenvalues, vectors = np.linalg.eigh(laplacian)
    eigenvalues[0] = 0
    return eigenvalues, vectors, edges


def axis_multiply(values, matrix, axis):
    return np.moveaxis(np.tensordot(matrix, values, axes=(1, axis)), 0, axis)


def edge_differences(table, radii):
    """Apply the exact edge rows of the grounded policy query without a dense joint solve."""
    # The graph Laplacian is a sum of one-axis operators. Its eigenvalues
    # are the sums of the one-axis eigenvalues in the corresponding bases.
    bases = [axis_basis(size, radius) for size, radius in zip(table.shape, radii)]
    eigenvalues = np.zeros(table.shape)
    rhs = table.astype(float, copy=True)
    rhs.flat[0] -= table.sum()  # Remove the component accounted for by the grounded anchor.
    modes = rhs
    for axis, (values, vectors, _) in enumerate(bases):
        shape = [1] * table.ndim
        shape[axis] = values.size
        eigenvalues += values.reshape(shape)
        modes = axis_multiply(modes, vectors.T, axis)
    eigenvalues.flat[0] = 1
    modes.flat[0] = 0
    levels = modes / eigenvalues
    for axis, (_, vectors, _) in enumerate(bases):
        levels = axis_multiply(levels, vectors, axis)
    for axis, (_, _, edges) in enumerate(bases):
        # Match the edge ordering used in policy.incidence.
        diff = np.take(levels, edges[:, 0], axis=axis) - np.take(levels, edges[:, 1], axis=axis)
        yield np.moveaxis(diff, axis, 0).ravel()


def score_tables(true, model, domain, thresholds):
    projector = projection.Projector(model, domain)
    tables = []
    for clique in domain.three_way():
        residual = true.marginal(clique) - projector(clique)
        raw = float(np.abs(residual).sum())
        transformed = any(attr in thresholds for attr in clique)
        if transformed:
            rows = list(edge_differences(residual, tuple(thresholds.get(attr) for attr in clique)))
            total_error = sum(float(np.abs(row).sum()) for row in rows)
            coordinates = sum(row.size for row in rows)
        else:
            total_error, coordinates = raw, residual.size
        tables.append(dict(clique=list(clique), transformed=transformed, coordinates=coordinates,
                           modified_mae=total_error / coordinates / true.total,
                           cell_l1=raw / true.total))
    age = [table for table in tables if table["transformed"]]
    other = [table for table in tables if not table["transformed"]]
    metrics = {}
    for subset, label in ((tables, "all"), (age, "age"), (other, "non_age")):
        metrics[f"modified_{label}"] = float(np.mean([row["modified_mae"] for row in subset]))
        metrics[f"cell_l1_{label}"] = float(np.mean([row["cell_l1"] for row in subset]))
    return metrics, tables
