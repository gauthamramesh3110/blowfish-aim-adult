"""Form and apply a Blowfish policy graph over an encoded data domain."""
from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.sparse import csc_array, hstack
from scipy.sparse.csgraph import connected_components

from _dense_solver import DenseGraphSolver


@dataclass(frozen=True)
class Policy:
    """One threshold radius per axis; ``None`` means a full graph."""

    thresholds: tuple

    def edges(self, axis, size):
        theta = self.thresholds[axis]
        if theta is None:
            return [(u, v) for u in range(size) for v in range(u + 1, size)]
        return [(u, v) for u in range(size)
                for v in range(u + 1, min(u + theta + 1, size))]

    def with_threshold(self, axis, theta):
        if not 1 <= theta:
            raise ValueError(f"theta must be positive, got {theta}")
        values = list(self.thresholds)
        values[axis] = theta
        return Policy(tuple(values))

    def describe(self, domain):
        """JSON-safe study metadata; not used to construct any graph."""
        attrs = []
        for axis, (name, size, bins) in enumerate(
                zip(domain.names, domain.sizes, domain.bins)):
            theta = self.thresholds[axis]
            item = {"name": name, "size": size, "ordinal": bins is not None,
                    "kind": "full" if theta is None else "threshold"}
            if theta is not None:
                item["theta"] = theta
            if bins is not None:
                lower, upper, width = bins
                item["encoding"] = {"kind": "fixed-width", "lower": lower,
                                    "upper": upper, "width": width}
            attrs.append(item)
        return {"name": domain.name, "attrs": attrs}


def make_policy(domain, thresholds):
    """Align a name-to-theta declaration with an encoded domain."""
    unknown = set(thresholds) - set(domain.names)
    if unknown:
        raise ValueError(f"policy names absent from domain: {sorted(unknown)}")
    values = []
    for axis, name in enumerate(domain.names):
        theta = thresholds.get(name)
        if theta is not None:
            if domain.bins[axis] is None:
                raise ValueError(f"threshold policy requires ordered encoding: {name}")
            if not 1 <= theta < domain.sizes[axis]:
                raise ValueError(
                    f"{name} theta must be in 1..{domain.sizes[axis] - 1}")
        values.append(theta)
    return Policy(tuple(values))


def product_incidence(S, sizes, policy):
    """Sparse incidence of the Cartesian product of the attribute graphs."""
    shape = [sizes[axis] for axis in S]
    idx = np.arange(int(np.prod(shape))).reshape(shape)
    sources, targets = [], []
    for local_axis, domain_axis in enumerate(S):
        for u, v in policy.edges(domain_axis, sizes[domain_axis]):
            sources.append(np.take(idx, u, axis=local_axis).ravel())
            targets.append(np.take(idx, v, axis=local_axis).ravel())
    if not sources:
        return csc_array((idx.size, 0), dtype=float)

    source = np.concatenate(sources)
    target = np.concatenate(targets)
    count = len(source)
    columns = np.arange(count)
    return csc_array(
        (np.concatenate([np.ones(count), -np.ones(count)]),
         (np.concatenate([source, target]),
          np.concatenate([columns, columns]))),
        shape=(idx.size, count))


def add_ground_columns(policy, bounded):
    """Append one anchor per component (bounded) or per cell (unbounded)."""
    cells = policy.shape[0]
    if bounded:
        _, labels = connected_components(policy @ policy.T, directed=False)
        vertices = np.unique(labels, return_index=True)[1]
    else:
        vertices = np.arange(cells)
    ground = csc_array(
        (np.ones(len(vertices)), (vertices, np.arange(len(vertices)))),
        shape=(cells, len(vertices)))
    return csc_array(hstack([policy, ground], format="csc"))


class Graph:
    """Sparse ``P_G``, its inverse-Laplacian solver, and exact sensitivity."""

    def __init__(self, S, sizes, policy, bounded=False):
        self.S = S
        self.bounded = bounded
        self.shape = [sizes[axis] for axis in S]
        self.k = int(np.prod(self.shape))

        incidence = product_incidence(S, sizes, policy)
        self.P_G = add_ground_columns(incidence, bounded)
        self.solver = DenseGraphSolver(self.P_G)
        self.delta = self.solver.sensitivity(
            incidence, include_ground=not bounded)
        self.penalty = self.solver.penalty

    def __repr__(self):
        relation = "bounded" if self.bounded else "unbounded"
        return (f"Graph{self.S} cells={self.k} edges={self.P_G.shape[1]} "
                f"delta={self.delta:.4f} {relation}")

    def transform(self, x):
        """Cell-space marginal to minimum-norm edge weights."""
        levels = self.solver.solve(np.asarray(x).ravel())
        return np.asarray(self.P_G.T @ levels).reshape(-1)

    def back(self, residual):
        """Edge-space residual to the cell-shaped adjoint gradient."""
        return self.solver.solve(self.P_G @ residual).reshape(self.shape)


@cache
def _graph(S, sizes, policy, bounded):
    return Graph(S, sizes, policy, bounded)


def graph(S, domain, policy, bounded=False):
    """Build once per marginal shape, policy, and neighbour relation."""
    return _graph(tuple(S), tuple(domain.sizes), policy, bounded)


if __name__ == "__main__":
    from _policy_checks import run
    run(graph)
