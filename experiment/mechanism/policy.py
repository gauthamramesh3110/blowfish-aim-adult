"""Build and apply the explicit sparse Blowfish policy matrix ``P_G``."""
from functools import cache

import numpy as np
from scipy.sparse import csc_array, eye, hstack


MAX_CELLS = 7_000


def validate(domain, thresholds):
    """Validate the study's name-to-radius policy declaration."""
    unknown = set(thresholds) - set(domain.names)
    if unknown:
        raise ValueError(f"policy names absent from domain: {sorted(unknown)}")
    for name, theta in thresholds.items():
        if domain.bin(name) is None:
            raise ValueError(f"threshold policy requires ordered encoding: {name}")
        if not 1 <= theta < domain.size(name):
            raise ValueError(f"{name} theta must be in 1..{domain.size(name) - 1}")


def attribute_edges(size, theta):
    """Edges for one attribute; ``None`` means the complete graph."""
    radius = size - 1 if theta is None else theta
    return [(source, target)
            for source in range(size)
            for target in range(source + 1, min(source + radius + 1, size))]


def incidence(shape, radii):
    """Signed CSC incidence of the Cartesian product, in C-order.

    For each attribute edge, connect its source and target cells in every
    remaining coordinate. No Kronecker products or implicit tensor operators
    are used.
    """
    cell = np.arange(int(np.prod(shape))).reshape(shape)
    sources, targets = [], []
    for axis, (size, theta) in enumerate(zip(shape, radii)):
        for source, target in attribute_edges(size, theta):
            sources.append(np.take(cell, source, axis=axis).ravel())
            targets.append(np.take(cell, target, axis=axis).ravel())
    if not sources:
        return csc_array((cell.size, 0), dtype=float)

    source = np.concatenate(sources)
    target = np.concatenate(targets)
    columns = np.arange(len(source))
    return csc_array(
        (np.concatenate([np.ones(len(source)), -np.ones(len(source))]),
         (np.concatenate([source, target]),
          np.concatenate([columns, columns]))),
        shape=(cell.size, len(source)))


def ground(edges, relation):
    """Make the connected incidence full-rank for the neighbour relation."""
    cells = edges.shape[0]
    if relation == "bounded":
        anchors = csc_array(([1.0], ([0], [0])), shape=(cells, 1))
    elif relation == "unbounded":
        anchors = eye(cells, format="csc")
    else:
        raise ValueError("relation must be 'bounded' or 'unbounded'")
    return csc_array(hstack([edges, anchors], format="csc"))


class PolicyGraph:
    """One marginal's ``P_G``, exact sensitivity, and inverse Laplacian."""

    def __init__(self, clique, shape, radii, relation):
        self.clique = clique
        self.shape = shape
        self.relation = relation
        self.cells = int(np.prod(shape))
        if self.cells > MAX_CELLS:
            raise ValueError(
                f"dense policy solver supports at most {MAX_CELLS:,} cells; "
                f"this marginal has {self.cells:,}")
        self.edges = incidence(shape, radii)
        self.P_G = ground(self.edges, relation)

        laplacian = (self.P_G @ self.P_G.T).toarray()
        self.penalty = float(np.sqrt(np.diag(laplacian)).sum())
        self.inverse = np.linalg.inv(laplacian)
        self.sensitivity = self._sensitivity(relation == "unbounded")

    def _sensitivity(self, include_ground):
        resistance = []
        if self.edges.shape[1]:
            starts = self.edges.indptr[:-1]
            source = self.edges.indices[starts]
            target = self.edges.indices[starts + 1]
            Z = self.inverse
            resistance.append((Z[source, source] + Z[target, target]
                               - 2.0 * Z[source, target]).max())
        if include_ground:
            resistance.append(np.diag(self.inverse).max())
        return float(np.sqrt(max(resistance, default=0.0)))

    def transform(self, marginal):
        levels = self.inverse @ np.asarray(marginal).reshape(-1)
        return np.asarray(self.P_G.T @ levels).reshape(-1)

    def __repr__(self):
        return (f"PolicyGraph{self.clique} cells={self.cells} "
                f"edges={self.P_G.shape[1]} sensitivity={self.sensitivity:.4f} "
                f"{self.relation}")


@cache
def _graph(clique, shape, radii, relation):
    return PolicyGraph(clique, shape, radii, relation)


def graph(clique, domain, thresholds, relation):
    """Build once per named clique, selected radii, and relation."""
    clique = tuple(clique)
    shape = domain.shape(clique)
    radii = tuple(thresholds.get(attribute) for attribute in clique)
    return _graph(clique, shape, radii, relation)
