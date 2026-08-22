"""Build and apply the Blowfish graph transform for a marginal.

An edge between values is a direct privacy promise. Attribute graphs combine
into a graph over marginal cells. ``Graph.transform`` maps cell counts to graph
edge weights; AIM adds noise to these weights instead of directly to counts.

``bounded`` determines which columns anchor the policy graph to the fixed-zero
absent-record vertex. The bottom row itself is omitted, so every such column is
simply a standard basis vector.

The numerical details are hidden in ``_dense_solver.py``. The public code asks
it to solve ``L z = x`` and then computes ``P_G.T @ z``. See
``experiment/studies/policy_comparison/README.md`` only when the
formulas or privacy accounting need to be audited.
"""
from functools import cache

import numpy as np
from scipy.sparse import csc_array, hstack
from scipy.sparse.csgraph import connected_components

from _dense_solver import DenseGraphSolver


def product_incidence(S, sch):
    """Sparse incidence of the Cartesian-product policy graph.

    Two cells are joined iff they differ on exactly one axis, and that axis's
    two values are joined in its own graph.  `np.take(idx, u, axis=ax)` is the
    slice of cells whose axis-`ax` value is `u`, so one per-axis edge becomes a
    whole column of cell edges at once.

    The product is enumerated directly rather than factored per axis.
    """
    shape = [sch.attrs[i].size for i in S]
    idx = np.arange(int(np.prod(shape))).reshape(shape)
    sources, targets = [], []
    for ax, a in enumerate(S):
        for u, v in sch.axis_edges(a):
            sources.append(np.take(idx, u, axis=ax).ravel())
            targets.append(np.take(idx, v, axis=ax).ravel())
    if not sources:
        return csc_array((idx.size, 0), dtype=float)

    source = np.concatenate(sources)
    target = np.concatenate(targets)
    m = len(source)
    columns = np.arange(m)
    return csc_array(
        (np.concatenate([np.ones(m), -np.ones(m)]),
         (np.concatenate([source, target]),
          np.concatenate([columns, columns]))),
        shape=(idx.size, m))


def add_ground_columns(policy, bounded):
    """Append one anchor per component (bounded) or per cell (unbounded)."""
    k = policy.shape[0]
    if bounded:
        _, labels = connected_components(policy @ policy.T, directed=False)
        vertices = np.unique(labels, return_index=True)[1]
    else:
        vertices = np.arange(k)

    ground = csc_array(
        (np.ones(len(vertices)), (vertices, np.arange(len(vertices)))),
        shape=(k, len(vertices)))
    return csc_array(hstack([policy, ground], format="csc"))


class Graph:
    """P_G for one marginal: sparse incidence, inverse Laplacian, sensitivity.

    The neighbour relation is set entirely by how many ground columns exist:

      unbounded  one per cell.  Every add/remove is a single step, so the
                 guarantee contains standard unbounded DP.  Every cell also
                 gets a direct shortcut to ground, which is what stops levels
                 accumulating along an ordinal axis.
      bounded    one per connected component -- the fewest that keep L
                 invertible.  n is public, records move rather than appear,
                 and with no per-cell shortcut the levels do accumulate.
    """

    def __init__(self, S, sch, bounded=False):
        self.S = S
        self.bounded = bounded
        self.sch = sch
        self.shape = [sch.attrs[i].size for i in S]
        self.k = int(np.prod(self.shape))

        policy = product_incidence(S, sch)
        self.P_G = add_ground_columns(policy, bounded)
        self.solver = DenseGraphSolver(self.P_G)
        self.delta = self.solver.sensitivity(
            policy, include_ground=not bounded)
        self.penalty = self.solver.penalty

    def __repr__(self):
        return (f"Graph{self.S} cells={self.k} edges={self.P_G.shape[1]} "
                f"delta={self.delta:.4f} "
                f"{'bounded' if self.bounded else 'unbounded'}")

    def transform(self, x):
        """Cell-space marginal -> edge weights x_G = P_G^-1 x."""
        levels = self.solver.solve(np.asarray(x).ravel())
        return np.asarray(self.P_G.T @ levels).reshape(-1)

    def back(self, r):
        """Edge-space residual -> cell-shaped gradient, i.e. (P_G^-1)^T r."""
        return self.solver.solve(self.P_G @ r).reshape(self.shape)


@cache
def graph(S, sch, bounded=False):
    """Policy graph for marginal S, built once and reused.

    Data independent -- it depends only on the policy, so building it costs no
    privacy budget and it can be cached freely.
    """
    return Graph(S, sch, bounded)


if __name__ == "__main__":
    from _policy_checks import run
    run(graph)
