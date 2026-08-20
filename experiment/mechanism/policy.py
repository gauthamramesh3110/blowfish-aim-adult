"""Build and apply the Blowfish graph transform for a marginal.

An edge between values is a direct privacy promise. Attribute graphs combine
into a graph over marginal cells. ``Graph.transform`` maps cell counts to graph
edge weights; AIM adds noise to these weights instead of directly to counts.

``bounded`` changes how the graph is connected to the special absent-record
(``bottom``) vertex. The graph also computes the exact sensitivity used to set
the noise scale.

The numerical details are hidden in ``_dense_solver.py``. The public code asks
it to solve ``L z = x`` and then takes differences across graph edges. See
``experiment/studies/policy_comparison/README.md`` only when the formulas or
privacy accounting need to be audited.
"""
import numpy as np

from _dense_solver import DenseGraphSolver

# ---- the policy graph of one marginal --------------------------------------

def product_edges(S, sch):
    """Edges of the Cartesian product graph, as two arrays of cell indices.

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
    return np.concatenate(sources), np.concatenate(targets)


def components(k, source, target):
    """Connected components of the policy graph, as a root label per vertex.

    Union-find, so no scipy.  Needed only to pick the bounded grounding points.
    """
    parent = np.arange(k)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(source.tolist(), target.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return np.array([find(i) for i in range(k)])


class Graph:
    """P_G for one marginal: edge list, inverse Laplacian, sensitivity.

    Vertex `k` is `bottom`.  It carries no row of P_G and its level is pinned
    at zero, so a bottom-edge column reads as a bare +1.

    The neighbour relation is set entirely by how many bottom edges exist:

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
        self.k = k = int(np.prod(self.shape))
        self.bottom = k                 # one extra vertex, pinned at level 0

        # the policy edges, plus the bottom edges.  `to_bottom` splits the two
        # kinds thereafter.
        graph_source, graph_target = product_edges(S, sch)
        if bounded:
            # one ground per component: enough to make L positive definite,
            # and no more.  The component totals are what is held fixed.
            roots = components(k, graph_source, graph_target)
            ground = np.unique(roots, return_index=True)[1]
        else:
            ground = np.arange(k)
        self.source = np.concatenate([graph_source, ground])
        self.target = np.concatenate([
            graph_target, np.full(len(ground), self.bottom)])
        self.to_bottom = self.target == self.bottom
        non_bottom_target = self.target[~self.to_bottom]

        # L = P_G P_G^T. A bottom edge adds one diagonal entry. This is +I
        # under unbounded DP and a selected diagonal under bounded DP.
        deg = (np.bincount(self.source, minlength=k)[:k]
               + np.bincount(non_bottom_target, minlength=k)[:k])
        self.solver = DenseGraphSolver(
            k, self.source, self.target, self.bottom)

        # Delta_2 = max column L2 norm of P_G^-1 P_G.  Expanding one column,
        # ||P_G^T Z c||^2 = c^T Z c -- the edge's effective resistance.
        #
        # The max runs over the *neighbour moves*, which is not the same as the
        # edge list.  Unbounded: a record may appear or vanish, so bottom edges
        # are genuine moves and count -- and a bottom edge reads Z[u,u], since
        # bottom itself is zero.  Bounded: n is public, so the bottom edges are
        # only there to ground L -- a mathematical device, not something an
        # adversary can do -- and including them would force Delta_2 = 1, since
        # a lone ground edge is a bridge.
        worst = ([self.solver.resistances(graph_source, graph_target).max()]
                 if len(graph_source) else [])
        if not bounded:
            worst.append(self.solver.diagonal().max())
        self.delta = float(np.sqrt(max(worst, default=0.0)))

        # SELECT penalty, spec 6.2: sum_i sqrt(inv(A^T A)[i,i]) with A = P_G^-1.
        # A^T A = Z P_G P_G^T Z = Z, so inv(A^T A) = L and the diagonal is the
        # degree.  Collapses to the cell count when the only edges are the
        # bottom ones, which is standard-DP AIM's A = I.
        self.penalty = float(np.sqrt(deg).sum())

    def __repr__(self):
        return (f"Graph{self.S} cells={self.k} edges={len(self.source)} "
                f"delta={self.delta:.4f} "
                f"{'bounded' if self.bounded else 'unbounded'}")

    def solve(self, v):
        """Return ``L^-1 @ v`` using the cached dense inverse."""
        return self.solver.solve(v)

    def levels(self, x):
        """Solve ``L z = x`` and append the bottom vertex's fixed zero."""
        z = np.zeros(self.bottom + 1)
        z[:self.k] = self.solve(x.ravel())
        return z

    def transform(self, x):
        """Cell-space marginal -> edge weights x_G = P_G^-1 x."""
        z = self.levels(x)
        return z[self.source] - z[self.target]

    def back(self, r):
        """Edge-space residual -> cell-shaped gradient, i.e. (P_G^-1)^T r."""
        w = (np.bincount(self.source, weights=r, minlength=self.bottom + 1)
             - np.bincount(self.target, weights=r, minlength=self.bottom + 1))
        return self.solve(w[:self.k]).reshape(self.shape)


_CACHE = {}


def graph(S, sch, bounded=False):
    """Policy graph for marginal S, built once and reused.

    Data independent -- it depends only on the policy, so building it costs no
    privacy budget and it can be cached freely.
    """
    key = (sch, S, bounded)
    if key not in _CACHE:
        _CACHE[key] = Graph(S, sch, bounded)
    return _CACHE[key]


if __name__ == "__main__":
    import itertools
    import time

    from data import load
    from datasets import adult
    from pgm import dataset, marginal

    recs, sch = load(adult)
    NDIM = sch.ndim

    print("--- 1-way marginals ---")
    print(f"{'attr':<16}{'k':>5}{'edges':>8}{'Delta2':>10}{'penalty':>10}")
    for a, name in enumerate(sch.names):
        g = graph((a,), sch)
        print(f"{name:<16}{g.k:>5}{len(g.source):>8}"
              f"{g.delta:>10.4f}{g.penalty:>10.1f}")

    print("\n--- 2-way candidates ---")
    print(f"{'S':<10}{'cells':>8}{'edges':>9}{'Delta2':>10}{'build':>9}")
    for i in range(NDIM):
        for j in range(i + 1, NDIM):
            t = time.time()
            g = graph((i, j), sch)
            print(f"{str((i,j)):<10}{g.k:>8}{len(g.source):>9}"
                  f"{g.delta:>10.4f}{time.time()-t:>8.1f}s")

    print("\n--- round trip: P_G x_G must return every cell, not just some ---")
    true = dataset(recs, sch)
    for S in [(0,), (3,), (2, 4), (0, 3)]:
        g = graph(S, sch)
        x = marginal(true, S, sch)
        xg = g.transform(x)
        back = (np.bincount(g.source, weights=xg, minlength=g.k + 1)
                - np.bincount(g.target, weights=xg, minlength=g.k + 1))[:g.k]
        print(f"  S={str(S):<8} max |P_G x_G - x| = "
              f"{np.abs(back - x.ravel()).max():.3e}")

    print("\n--- multiple paths can lower sensitivity below the tree value 1 ---")
    # Income is K_2 with both cells also joined to bottom: a triangle, not a
    # tree. Its parallel paths lower the effective resistance below 1.
    g = graph((4,), sch)
    print(f"  income (K_2 + 2 bottom edges): Delta2 = {g.delta:.4f}")
    assert np.isclose(g.delta, np.sqrt(2 / 3))

    print("\n--- dense solve residual, every marginal and both relations ---")
    # Reapply P_G P_G^T through the edge list and check that it recovers v.
    rng = np.random.default_rng(0)
    worst = 0.0
    for r in (1, 2):
        for S in itertools.combinations(range(NDIM), r):
            for bounded in (False, True):
                g = graph(S, sch, bounded)
                v = rng.normal(size=g.k)
                z = g.solve(v)
                levels = np.append(z, 0.0)
                edge_values = levels[g.source] - levels[g.target]
                rebuilt = (np.bincount(g.source, weights=edge_values,
                                       minlength=g.bottom + 1)
                           - np.bincount(g.target, weights=edge_values,
                                         minlength=g.bottom + 1))[:g.k]
                worst = max(worst, np.abs(rebuilt - v).max())
    print(f"  max |L @ solve(v) - v| = {worst:.2e}")
    assert worst < 1e-8

    print("\n--- the dense solver intentionally stops above two-way size ---")
    try:
        graph((0, 1, 2), sch)
    except ValueError as e:
        print(f"  {e}")
    else:
        raise AssertionError("dense size guard did not run")

    print("\n--- two schemas in one process must not share a cache entry ---")
    # The cache used to be keyed by (S, bounded) alone, so a second schema would
    # have been handed the first one's graph -- wrong numbers, no error.
    from schema import Attribute, Schema, threshold
    other = Schema("other", (Attribute("a", 5, threshold(1), True),
                             Attribute("b", 4, threshold(1), True)))
    a, b = graph((0, 1), sch), graph((0, 1), other)
    print(f"  adult (0,1): k={a.k:>6}  Delta2={a.delta:.4f}")
    print(f"  other (0,1): k={b.k:>6}  Delta2={b.delta:.4f}")
    assert a is not b and a.k != b.k, "cache collision across schemas"
    assert graph((0, 1), sch) is a, "cache should still hit within a schema"
    print("  distinct graphs, and each schema still hits its own entry")
