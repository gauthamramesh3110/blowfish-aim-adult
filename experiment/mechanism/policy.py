"""Blowfish policy graphs, built explicitly -- one P_G per measured marginal.

A Blowfish policy is one graph per attribute.  Two databases are neighbours if
one record moves along a single edge, so an edge (u,v) is a promise that values
u and v stay indistinguishable.  More edges = stronger protection.  Attributes
combine by the graph Cartesian product: two cells are adjacent iff they differ
on exactly one axis, and that axis's two values are joined in its own graph.

The transform (Design paper, Theorem 4.1) is

    W x  =  W_G x_G      with   x_G = P_G^-1 x,   W_G = W P_G

so running a standard-DP mechanism on (W_G, x_G) yields the Blowfish guarantee
on (W, x).  P_G is the signed vertex-edge incidence matrix and its right
inverse is P_G^-1 = P_G^T (P_G P_G^T)^-1 (Design paper, Lemma 4.8).

Neighbours differ by adding or removing one record, as in AIM.  That is the
Design paper's Case I -- the graph carries an extra vertex `bottom` meaning
"this record is absent", every cell is joined to it, and a bottom-edge
contributes a column with a single +1 rather than a +1/-1 pair.

Two consequences, both good:

  * P_G P_G^T = L_graph + I is positive definite, so nothing has to be grounded
    and there is no per-component bookkeeping.  `bottom` is simply vertex k,
    pinned at zero.
  * n is not public -- it is exactly what differs between neighbours -- so
    aim.py measures it rather than reading it.  Partition block totals are
    likewise not free; they cost budget like anything else.

The product graph is materialised as an explicit edge list, but **neither P_G
nor L nor L^-1 is ever built**.  P_G is a gather or scatter over the edge list;
L^-1 is applied through the Kronecker structure of the Cartesian product, which
`Kron` below sets out.  That is what keeps this module linear rather than
quadratic in the cell count: age x hours x education.num is 109,792 cells,
where a dense inverse would be 90 GB, and it builds in a tenth of a second.

What still scales is the edge list itself, since the released quantity is one
number per edge.  All five attributes at once is 36M edges -- large, but O(E)
rather than O(cells^2).
"""
import numpy as np

from data import SIZES

NDIM = len(SIZES)


# ---- per-attribute graphs (spec section 4) ---------------------------------

def complete(k):
    """Full protection: every pair indistinguishable, standard-DP strength."""
    return [(i, j) for i in range(k) for j in range(i + 1, k)]


def threshold(k, theta):
    """Values within theta of each other are indistinguishable."""
    return [(i, j) for i in range(k) for j in range(i + 1, min(i + theta + 1, k))]


def blocks_graph(blocks):
    """Partition: complete inside each block, nothing across it."""
    return [(i, j) for lo, hi in blocks
            for i in range(lo, hi) for j in range(i + 1, hi)]


# One entry per attribute of data.ATTRS, matching spec section 4.
#
# The three kinds are not interchangeable, and which one an attribute gets is
# decided by the attribute, not by taste:
#
#   threshold   the axis is ordered and "nearby" means something, so protection
#               can degrade with distance.  This is the only kind that relaxes
#               anything, and the only one a range query can exploit.
#   partition   unordered, but with a coarsening that is safe to disclose.  The
#               block is revealed exactly (section 10); the detail inside is not.
#   full        unordered with no safe coarsening, or small enough that any
#               coarsening is the whole domain.  Complete graph = standard-DP
#               strength on that axis: nothing is relaxed, nothing is given up.
#
# The protected attributes -- sex, race, marital.status, relationship, income --
# all take `full`.  A partition on any of them would publish the block, and for
# these there is no block that is safe to publish.

WORKCLASS_BLOCKS = [(0, 3), (3, 4), (4, 6), (6, 9)]   # gov / private / self / unclear

# professional / admin-sales / blue-collar / service / unclear
OCCUPATION_BLOCKS = [(0, 3), (3, 5), (5, 10), (10, 13), (13, 15)]

# north-america / latin-america / europe / asia / unclear
COUNTRY_BLOCKS = [(0, 2), (2, 16), (16, 28), (28, 39), (39, 42)]

POLICY = [
    ("threshold", 7),                 # age            -- within 7 years
    ("threshold", 8),                 # hours.per.week -- within 8 hours
    ("threshold", 2),                 # education.num  -- within 2 levels
    ("partition", WORKCLASS_BLOCKS),  # workclass      -- 4 blocks
    ("full", None),                   # income         -- complete graph K_2
    ("threshold", 2),                 # fnlwgt         -- within 2 bins
    ("threshold", 2),                 # capital.gain   -- within 2 bins
    ("threshold", 2),                 # capital.loss   -- within 2 bins
    ("full", None),                   # marital.status -- K_7
    ("partition", OCCUPATION_BLOCKS),  # occupation    -- 5 blocks
    ("full", None),                   # relationship   -- K_6
    ("full", None),                   # race           -- K_5
    ("full", None),                   # sex            -- K_2
    ("partition", COUNTRY_BLOCKS),    # native.country -- 5 regions
]

assert len(POLICY) == NDIM, "one policy entry per attribute"


def axis_edges(a):
    """The policy graph on attribute a, as an edge list."""
    kind, arg = POLICY[a]
    if kind == "threshold":
        return threshold(SIZES[a], arg)
    if kind == "partition":
        return blocks_graph(arg)
    return complete(SIZES[a])


# ---- the policy graph of one marginal --------------------------------------

def product_edges(S):
    """Edges of the Cartesian product graph, as two arrays of cell indices.

    Two cells are joined iff they differ on exactly one axis, and that axis's
    two values are joined in its own graph.  `np.take(idx, u, axis=ax)` is the
    slice of cells whose axis-`ax` value is `u`, so one per-axis edge becomes a
    whole column of cell edges at once.

    The product is enumerated directly rather than factored per axis.
    """
    shape = [SIZES[i] for i in S]
    idx = np.arange(int(np.prod(shape))).reshape(shape)
    U, V = [], []
    for ax, a in enumerate(S):
        for u, v in axis_edges(a):
            U.append(np.take(idx, u, axis=ax).ravel())
            V.append(np.take(idx, v, axis=ax).ravel())
    return np.concatenate(U), np.concatenate(V)


def axis_laplacian(a):
    """L_a, the Laplacian of attribute a's own policy graph.  k_a x k_a."""
    k = SIZES[a]
    L = np.zeros((k, k))
    for u, v in axis_edges(a):
        L[u, u] += 1
        L[v, v] += 1
        L[u, v] -= 1
        L[v, u] -= 1
    return L


def _rotate(T, mats, xp, skip=0):
    """Apply the Kronecker product of `mats` to tensor `T`.

    `skip` leading axes are left alone, so the same routine serves a single
    vector and a batch of them.
    """
    for a, M in enumerate(mats):
        T = xp.tensordot(M, T, axes=([1], [a + skip]))
        T = xp.moveaxis(T, 0, a + skip)
    return T


class Kron:
    """L^-1 through the product graph's Kronecker structure -- never formed.

    The Cartesian product's Laplacian is a Kronecker *sum* of the per-attribute
    ones, so it diagonalises in the product of their eigenbases:

        L_graph = (x)_a Q_a  .  diag(sum_a lam_a)  .  ((x)_a Q_a)^T

    What the bottom edges add on top is the only thing that differs between the
    two neighbour relations, and it decides how much work this costs:

      unbounded  one bottom edge per cell, so L = L_graph + I.  The eigenvalues
                 shift by one, nothing else changes, and lam_min is exactly 1.
      bounded    one per connected component, so L = L_graph + E E^T with E
                 holding c indicator columns.  In the eigenbasis that is a
                 diagonal plus a rank-c term, and the diagonal is singular on
                 exactly the c null modes -- there are as many components as
                 zero eigenvalues.  Block-eliminating the invertible part turns
                 it back into diagonal plus rank 2c.

    Either way the inverse is `diag(d) + G H^T` in the eigenbasis, held in
    O(k*c + sum_a k_a^2) rather than the k^2 of a dense inverse.  Everything
    below -- applying Z, its diagonal, effective resistances -- is a contraction
    against the per-axis eigenvectors.
    """

    def __init__(self, shape, axes, ground_coords, tol=1e-8):
        self.shape = list(shape)
        self.k = int(np.prod(shape)) if shape else 1
        pairs = [np.linalg.eigh(axis_laplacian(a)) for a in axes]
        self.lams = [w for w, _ in pairs]
        self.Qs = [Q for _, Q in pairs]

        lam = self.lams[0]
        for w in self.lams[1:]:
            lam = np.add.outer(lam, w).ravel()

        if not ground_coords:                       # unbounded: L = L_graph + I
            self.d = 1.0 / (lam + 1.0)
            self.G = np.zeros((self.k, 0))
            self.H = np.zeros((self.k, 0))
            return

        c = len(ground_coords)
        # F[:, j] = Q^T e_g = Q[g, :], and Q[g, i] factorises over the axes.
        F = np.empty((self.k, c))
        for j, g in enumerate(ground_coords):
            col = np.array([1.0])
            for a, ga in enumerate(g):
                col = np.outer(col, self.Qs[a][ga]).ravel()
            F[:, j] = col

        null = lam <= tol * max(lam.max(), 1.0)
        assert null.sum() == c, f"{null.sum()} null modes but {c} grounds"
        self.d = np.where(null, 0.0, 1.0 / np.where(null, 1.0, lam))

        Y = self.d[:, None] * F
        W = np.linalg.inv(np.eye(c) + F.T @ Y)

        def Bi(M):                                  # the invertible P block
            return self.d[:, None] * M - Y @ (W @ (Y.T @ M))

        Nsel = np.zeros((self.k, c))
        Nsel[np.flatnonzero(null), np.arange(c)] = 1.0
        FN, BiF = Nsel.T @ F, Bi(F)
        Sc = FN @ (np.eye(c) - F.T @ BiF) @ FN.T    # Schur complement, c x c
        K = np.linalg.solve(Sc, Nsel.T - FN @ BiF.T)

        self.G = np.hstack([-Y @ W, Nsel - Bi(F @ FN.T)])
        self.H = np.hstack([Y, K.T])

    # ---- applying Z ---------------------------------------------------------

    def pack(self, xp):
        """The arrays `solve` needs, converted to `xp` (numpy or jax.numpy)."""
        return (tuple(xp.asarray(Q) for Q in self.Qs),
                tuple(xp.asarray(Q.T.copy()) for Q in self.Qs),
                xp.asarray(self.d), xp.asarray(self.G), xp.asarray(self.H))

    def solve(self, packed, v, xp):
        """Z @ v, as rotate -> scale -> rotate back."""
        Q, QT, d, G, H = packed
        f = _rotate(v.reshape(self.shape), QT, xp).reshape(-1)
        g = d * f
        if G.shape[1]:
            g = g + G @ (H.T @ f)
        return _rotate(g.reshape(self.shape), Q, xp).reshape(-1)

    # ---- the two quantities Delta_2 is built from ---------------------------

    def diagonal(self):
        """diag(Z): Z[u,u] for every cell, without forming a row of Z."""
        out = _rotate(self.d.reshape(self.shape),
                      [Q ** 2 for Q in self.Qs], np).reshape(-1)
        for m in range(self.G.shape[1]):
            g = _rotate(self.G[:, m].reshape(self.shape), self.Qs, np).reshape(-1)
            h = _rotate(self.H[:, m].reshape(self.shape), self.Qs, np).reshape(-1)
            out = out + g * h
        return out

    def resistances(self, ax, edges):
        """Effective resistance of every product edge lying along axis `ax`.

        One axis edge (p, q) is a whole column of product edges -- one for each
        combination of the other axes' coordinates -- and they all share the
        same per-axis factor, so the batch is computed in one contraction.
        Returns (len(edges), prod of the other axes).
        """
        ka = self.shape[ax]
        other = [s for b, s in enumerate(self.shape) if b != ax]
        rest = int(np.prod(other)) if other else 1
        p, q = np.array([e[0] for e in edges]), np.array([e[1] for e in edges])
        delta = self.Qs[ax][p] - self.Qs[ax][q]            # (E, ka)
        Qo = [Q for b, Q in enumerate(self.Qs) if b != ax]

        def collapse(vec, w):
            T = np.moveaxis(vec.reshape(self.shape), ax, 0).reshape(ka, rest)
            return (w @ T).reshape(len(edges), *other)

        r = _rotate(collapse(self.d, delta ** 2), [Q ** 2 for Q in Qo], np, skip=1)
        r = r.reshape(len(edges), rest)
        for m in range(self.G.shape[1]):
            g = _rotate(collapse(self.G[:, m], delta), Qo, np, skip=1)
            h = _rotate(collapse(self.H[:, m], delta), Qo, np, skip=1)
            r = r + g.reshape(len(edges), rest) * h.reshape(len(edges), rest)
        return r

    def dense(self):
        """Materialise Z.  Tests only -- this is the k x k the class avoids."""
        Q = np.array([[1.0]])
        for q in self.Qs:
            Q = np.kron(Q, q)
        return Q @ (np.diag(self.d) + self.G @ self.H.T) @ Q.T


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

    def __init__(self, S, bounded=False):
        self.S = S
        self.bounded = bounded
        self.shape = [SIZES[i] for i in S]
        self.k = k = int(np.prod(self.shape))
        self.bottom = k                 # one extra vertex, pinned at level 0

        # the policy edges, plus the bottom edges.  `to_bottom` splits the two
        # kinds thereafter.
        gu, gv = product_edges(S)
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

        # L = P_G P_G^T.  A bottom-edge column is a bare +1, so it lands on the
        # diagonal only -- which is exactly why L = L_graph + I is invertible.
        # It is never built: `Kron` inverts it through the Kronecker structure
        # of the product, in memory linear rather than quadratic in the cells.
        deg = (np.bincount(self.U, minlength=k)[:k]
               + np.bincount(v, minlength=k)[:k])
        coords = ([np.unravel_index(int(g), tuple(self.shape)) for g in ground]
                  if bounded else [])
        self.kron = Kron(self.shape, S, coords)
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
                 for ax, a in enumerate(S) if (e := axis_edges(a))]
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


def graph(S, bounded=False):
    """Policy graph for marginal S, built once and reused.

    Data independent -- it depends only on the policy, so building it costs no
    privacy budget and it can be cached freely.
    """
    key = (S, bounded)
    if key not in _CACHE:
        _CACHE[key] = Graph(S, bounded)
    return _CACHE[key]


if __name__ == "__main__":
    import itertools
    import time

    from data import ATTRS, load
    from pgm import dataset, marginal

    print("--- 1-way marginals ---")
    print(f"{'attr':<16}{'k':>5}{'edges':>8}{'Delta2':>10}{'penalty':>10}")
    for a, name in enumerate(ATTRS):
        g = graph((a,))
        print(f"{name:<16}{g.k:>5}{len(g.U):>8}{g.delta:>10.4f}{g.penalty:>10.1f}")

    print("\n--- 2-way candidates ---")
    print(f"{'S':<10}{'cells':>8}{'edges':>9}{'Delta2':>10}{'build':>9}")
    for i in range(NDIM):
        for j in range(i + 1, NDIM):
            t = time.time()
            g = graph((i, j))
            print(f"{str((i,j)):<10}{g.k:>8}{len(g.U):>9}"
                  f"{g.delta:>10.4f}{time.time()-t:>8.1f}s")

    print("\n--- round trip: P_G x_G must return every cell, not just some ---")
    true = dataset(load())
    for S in [(0,), (3,), (2, 4), (0, 3)]:
        g = graph(S)
        x = marginal(true, S)
        xg = g.transform(x)
        back = (np.bincount(g.U, weights=xg, minlength=g.k + 1)
                - np.bincount(g.V, weights=xg, minlength=g.k + 1))[:g.k]
        print(f"  S={str(S):<8} max |P_G x_G - x| = "
              f"{np.abs(back - x.ravel()).max():.3e}")

    print("\n--- a tree must give exactly 1 (Design paper, Lemma 4.9) ---")
    # a path with bottom attached to one end only is a tree; our graphs attach
    # bottom to every cell, so this checks the machinery, not the policy.
    g = graph((4,))
    print(f"  income (K_2 + 2 bottom edges): Delta2 = {g.delta:.4f}")

    print("\n--- Kron against a dense inv(L), every marginal, both relations ---")
    # The structured solve is the only thing standing between this module and
    # the k x k inverse it used to build, so it is checked against that inverse
    # everywhere it is still affordable to form one.
    rng = np.random.default_rng(0)
    worst = {"Z v": 0.0, "diag Z": 0.0, "resistance": 0.0}
    for r in (1, 2):
        for S in itertools.combinations(range(NDIM), r):
            for bounded in (False, True):
                g = graph(S, bounded)
                Zd = g.kron.dense()
                v = rng.normal(size=g.k)
                worst["Z v"] = max(worst["Z v"], np.abs(g.solve(v) - Zd @ v).max())
                worst["diag Z"] = max(worst["diag Z"],
                                      np.abs(g.kron.diagonal() - np.diag(Zd)).max())
                idx = np.arange(g.k).reshape(g.shape)
                for ax, a in enumerate(S):
                    if not (ed := axis_edges(a)):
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
        g = graph(S)
        dense = g.k ** 2 * 8
        unit = f"{dense/2**30:,.0f} GB" if dense > 2**30 else f"{dense/2**20:.0f} MB"
        print(f"{str(S):<12}{g.k:>10,}{len(g.U):>12,}{g.delta:>9.4f}"
              f"{time.time()-t:>7.1f}s{unit:>19}")
