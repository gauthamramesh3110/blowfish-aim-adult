"""Public weighted-count candidates and exact bounded sensitivities."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse.csgraph import shortest_path

from experiment.mechanism import policy


def distances(edges):
    adjacency = -(edges @ edges.T)
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    return shortest_path(adjacency, directed=False, unweighted=True)


def distance_weights(paths, source, target):
    length = paths[source, target]
    if not np.isfinite(length) or length <= 0:
        raise ValueError("query endpoints must be distinct and connected")
    row = paths[source]
    return np.where(np.isfinite(row), np.minimum(1, row / length), 0)


@dataclass(frozen=True, eq=False)
class Matrix:
    matrix: np.ndarray


@dataclass(frozen=True, eq=False)
class Query:
    id: str
    scope: tuple
    dp: float
    bf: float
    correction: np.ndarray | None = None
    graph: Matrix | None = None

    def answers(self, counts):
        cells = np.asarray(counts).ravel()
        return cells if self.graph is None else self.graph.matrix @ cells

    def sensitivity(self, blowfish):
        return self.bf if blowfish else self.dp

    def correction_bound(self, blowfish):
        if self.correction is None:
            return 2.0
        return float(np.abs(self.correction).sum()) * self.sensitivity(blowfish)


def scalar_query(name, scope, row, edges):
    row = np.asarray(row, dtype=float)
    centered = row - row.mean()
    span = float(np.ptp(row))
    if not span:
        raise ValueError("a scalar candidate must have nonconstant weights")
    edge_max = float(np.max(np.abs(edges.T @ row), initial=0))
    correction = centered / np.dot(centered, centered)
    # Round up because these values also bound changes to the private score.
    dp = math.nextafter(span, math.inf)
    bf = math.nextafter(edge_max, math.inf) if edge_max else 0.0
    return Query(name, scope, dp, bf, correction,
                 Matrix(row.reshape(1, -1)))


def bank(domain, max_three_cells, age, theta, group="income"):
    size = domain.size(age)
    if not 1 <= theta < size:
        raise ValueError(f"theta must be in 1..{size - 1}")
    scopes = domain.one_way() + domain.two_way() + [
        scope for scope in domain.three_way() if domain.cells(scope) <= max_three_cells
    ]
    sensitivity = math.sqrt(2)
    histograms = tuple(
        Query("hist:" + ",".join(scope), scope, sensitivity, sensitivity)
        for scope in scopes if domain.cells(scope) > 1
    )
    age_edges = policy.incidence((size,), (theta,))
    paths = distances(age_edges)
    scalars = []
    derived_scopes = [(age,)]
    if group != age and group in domain.names and domain.size(group) > 1:
        derived_scopes.append(tuple(name for name in domain.names if name in (age, group)))
    for scope in derived_scopes:
        shape = domain.shape(scope)
        edges = age_edges if len(scope) == 1 else policy.incidence(
            shape, tuple(theta if name == age else None for name in scope))
        positions = np.indices(shape)
        representatives = []
        for source in dict.fromkeys((0, (size - 1) // 2, size - 1)):
            target = int(paths[source].argmax())
            weights = distance_weights(paths, source, target)
            for category in range(domain.size(group) if len(scope) == 2 else 1):
                array = weights[positions[scope.index(age)]]
                label = f"distance:{age}:{source}-{target}"
                if len(scope) == 2:
                    array = array * (positions[scope.index(group)] == category)
                    label += f":{group}:{category}"
                row = array.ravel()
                centered = row - row.mean()
                if any(np.allclose(centered, sign * previous, rtol=0, atol=1e-12)
                       for previous in representatives for sign in (-1, 1)):
                    continue
                representatives.append(centered)
                scalars.append(scalar_query(label, scope, row, edges))
    return histograms + tuple(scalars)
