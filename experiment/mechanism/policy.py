"""Build and apply the Blowfish graph transform for a marginal.

An edge between values is a direct privacy promise. Attribute graphs combine
into a graph over marginal cells. ``Graph.transform`` maps cell counts to graph
edge weights; AIM adds noise to these weights instead of directly to counts.

``bounded`` changes how the graph is connected to the special absent-record
(``bottom``) vertex. The graph also computes the exact sensitivity used to set
the noise scale.

The internal ``_kron.Kron`` implementation is the advanced part. It applies
the required inverse through Kronecker structure so the code never builds an
impossibly large dense matrix. See ``docs/policy-aware-aim-spec.md`` only when
the formulas or privacy accounting need to be audited.
"""
import numpy as np

from _kron import Kron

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
    U, V = [], []
    for ax, a in enumerate(S):
        for u, v in sch.axis_edges(a):
            U.append(np.take(idx, u, axis=ax).ravel())
            V.append(np.take(idx, v, axis=ax).ravel())
    return np.concatenate(U), np.concatenate(V)


def components(k, u, v):
    """Connected components of the policy graph, as a root label per vertex.

    Union-find, so no scipy.  Needed only to pick the bounded grounding points.
    """
    parent = np.arange(k)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(u.tolist(), v.tolist()):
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
        gu, gv = product_edges(S, sch)
        if bounded:
            # one ground per component: enough to make L positive definite,
            # and no more.  The component totals are what is held fixed.
            roots = components(k, gu, gv)
            ground = np.unique(roots, return_index=True)[1]
        else:
            ground = np.arange(k)
        self.U = np.concatenate([gu, ground])
        self.V = np.concatenate([gv, np.full(len(ground), self.bottom)])
        self.to_bottom = self.V == self.bottom
        v = self.V[~self.to_bottom]

        # L = P_G P_G^T. A bottom edge adds one diagonal entry. This is +I
        # under unbounded DP and a selected diagonal under bounded DP. L is
        # never built: `_kron.Kron` uses the product's Kronecker structure.
        deg = (np.bincount(self.U, minlength=k)[:k]
               + np.bincount(v, minlength=k)[:k])
        coords = ([np.unravel_index(int(g), tuple(self.shape)) for g in ground]
                  if bounded else [])
        self.kron = Kron(self.shape, S, sch, coords)
        self._packed = self.kron.pack(np)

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
        worst = [self.kron.resistances(ax, e).max()
                 for ax, a in enumerate(S) if (e := sch.axis_edges(a))]
        if not bounded:
            worst.append(self.kron.diagonal().max())
        self.delta = float(np.sqrt(max(worst)))

        # SELECT penalty, spec 6.2: sum_i sqrt(inv(A^T A)[i,i]) with A = P_G^-1.
        # A^T A = Z P_G P_G^T Z = Z, so inv(A^T A) = L and the diagonal is the
        # degree.  Collapses to the cell count when the only edges are the
        # bottom ones, which is stock AIM's A = I.
        self.penalty = float(np.sqrt(deg).sum())

    def __repr__(self):
        return (f"Graph{self.S} cells={self.k} edges={len(self.U)} "
                f"delta={self.delta:.4f} "
                f"{'bounded' if self.bounded else 'unbounded'}")

    def solve(self, v, xp=np, packed=None):
        """Z @ v, without Z: see `Kron`."""
        return self.kron.solve(packed or self._packed, v, xp)

    def levels(self, x):
        """Z @ x, with `bottom` appended at zero so z[U]-z[V] just works."""
        z = np.zeros(self.bottom + 1)
        z[:self.k] = self.solve(x.ravel())
        return z

    def transform(self, x):
        """Cell-space marginal -> edge weights x_G = P_G^-1 x."""
        z = self.levels(x)
        return z[self.U] - z[self.V]

    def back(self, r):
        """Edge-space residual -> cell-shaped gradient, i.e. (P_G^-1)^T r."""
        w = (np.bincount(self.U, weights=r, minlength=self.bottom + 1)
             - np.bincount(self.V, weights=r, minlength=self.bottom + 1))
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
        print(f"{name:<16}{g.k:>5}{len(g.U):>8}{g.delta:>10.4f}{g.penalty:>10.1f}")

    print("\n--- 2-way candidates ---")
    print(f"{'S':<10}{'cells':>8}{'edges':>9}{'Delta2':>10}{'build':>9}")
    for i in range(NDIM):
        for j in range(i + 1, NDIM):
            t = time.time()
            g = graph((i, j), sch)
            print(f"{str((i,j)):<10}{g.k:>8}{len(g.U):>9}"
                  f"{g.delta:>10.4f}{time.time()-t:>8.1f}s")

    print("\n--- round trip: P_G x_G must return every cell, not just some ---")
    true = dataset(recs, sch)
    for S in [(0,), (3,), (2, 4), (0, 3)]:
        g = graph(S, sch)
        x = marginal(true, S, sch)
        xg = g.transform(x)
        back = (np.bincount(g.U, weights=xg, minlength=g.k + 1)
                - np.bincount(g.V, weights=xg, minlength=g.k + 1))[:g.k]
        print(f"  S={str(S):<8} max |P_G x_G - x| = "
              f"{np.abs(back - x.ravel()).max():.3e}")

    print("\n--- multiple paths can lower sensitivity below the tree value 1 ---")
    # Income is K_2 with both cells also joined to bottom: a triangle, not a
    # tree. Its parallel paths lower the effective resistance below 1.
    g = graph((4,), sch)
    print(f"  income (K_2 + 2 bottom edges): Delta2 = {g.delta:.4f}")
    assert np.isclose(g.delta, np.sqrt(2 / 3))

    print("\n--- Kron against a dense inv(L), every marginal, both relations ---")
    # The structured solve is the only thing standing between this module and
    # the k x k inverse it used to build, so it is checked against that inverse
    # everywhere it is still affordable to form one.
    rng = np.random.default_rng(0)
    worst = {"Z v": 0.0, "diag Z": 0.0, "resistance": 0.0}
    for r in (1, 2):
        for S in itertools.combinations(range(NDIM), r):
            for bounded in (False, True):
                g = graph(S, sch, bounded)
                Zd = g.kron.dense()
                v = rng.normal(size=g.k)
                worst["Z v"] = max(worst["Z v"], np.abs(g.solve(v) - Zd @ v).max())
                worst["diag Z"] = max(worst["diag Z"],
                                      np.abs(g.kron.diagonal() - np.diag(Zd)).max())
                idx = np.arange(g.k).reshape(g.shape)
                for ax, a in enumerate(S):
                    if not (ed := sch.axis_edges(a)):
                        continue
                    got = g.kron.resistances(ax, ed)
                    for j, (p, q) in enumerate(ed):
                        U = np.take(idx, p, axis=ax).ravel()
                        V = np.take(idx, q, axis=ax).ravel()
                        exp = Zd[U, U] + Zd[V, V] - 2 * Zd[U, V]
                        worst["resistance"] = max(worst["resistance"],
                                                  np.abs(got[j] - exp).max())
    for name, e in worst.items():
        print(f"  max |{name:<11} - dense| = {e:.2e}")
    assert max(worst.values()) < 1e-8

    print("\n--- past the dense ceiling: what inv(L) could never have held ---")
    print(f"{'S':<12}{'cells':>10}{'edges':>12}{'Delta2':>9}{'build':>8}"
          f"{'dense Z would be':>19}")
    for S in [(0, 1), (0, 1, 2), (0, 1, 2, 3, 4)]:
        t = time.time()
        g = graph(S, sch)
        dense = g.k ** 2 * 8
        unit = f"{dense/2**30:,.0f} GB" if dense > 2**30 else f"{dense/2**20:.0f} MB"
        print(f"{str(S):<12}{g.k:>10,}{len(g.U):>12,}{g.delta:>9.4f}"
              f"{time.time()-t:>7.1f}s{unit:>19}")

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
