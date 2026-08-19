"""Structured inverse used internally by the Blowfish policy graph.

This is the advanced numerical part of the project. ``policy.py`` owns the
privacy concepts; this module only makes the required Laplacian inverse fit in
memory without changing its exact result.
"""
import numpy as np


def axis_laplacian(a, sch):
    """Laplacian of one attribute's policy graph."""
    k = sch.attrs[a].size
    L = np.zeros((k, k))
    for u, v in sch.axis_edges(a):
        L[u, u] += 1
        L[v, v] += 1
        L[u, v] -= 1
        L[v, u] -= 1
    return L


def _rotate(T, mats, xp, skip=0):
    """Apply the Kronecker product of ``mats`` to tensor ``T``."""
    for a, M in enumerate(mats):
        T = xp.tensordot(M, T, axes=([1], [a + skip]))
        T = xp.moveaxis(T, 0, a + skip)
    return T


class Kron:
    """Apply the inverse Laplacian without constructing its dense matrix.

    A Cartesian-product graph has a Kronecker-sum Laplacian, so it diagonalises
    in the product of the per-attribute eigenbases. Bottom edges add either an
    identity term (unbounded) or a low-rank term (bounded). The inverse can
    therefore be stored in linear rather than quadratic memory.
    """

    def __init__(self, shape, axes, sch, ground_coords, tol=1e-8):
        self.shape = list(shape)
        self.k = int(np.prod(shape)) if shape else 1
        pairs = [np.linalg.eigh(axis_laplacian(a, sch)) for a in axes]
        self.lams = [w for w, _ in pairs]
        self.Qs = [Q for _, Q in pairs]

        lam = self.lams[0]
        for w in self.lams[1:]:
            lam = np.add.outer(lam, w).ravel()

        if not ground_coords:  # unbounded: L = L_graph + I
            self.d = 1.0 / (lam + 1.0)
            self.G = np.zeros((self.k, 0))
            self.H = np.zeros((self.k, 0))
            return

        c = len(ground_coords)
        # F[:, j] = Q^T e_g = Q[g, :], factored over the axes.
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

        def Bi(M):
            return self.d[:, None] * M - Y @ (W @ (Y.T @ M))

        Nsel = np.zeros((self.k, c))
        Nsel[np.flatnonzero(null), np.arange(c)] = 1.0
        FN, BiF = Nsel.T @ F, Bi(F)
        Sc = FN @ (np.eye(c) - F.T @ BiF) @ FN.T
        K = np.linalg.solve(Sc, Nsel.T - FN @ BiF.T)

        self.G = np.hstack([-Y @ W, Nsel - Bi(F @ FN.T)])
        self.H = np.hstack([Y, K.T])

    def pack(self, xp):
        """Arrays needed by ``solve``, converted to NumPy or JAX."""
        return (tuple(xp.asarray(Q) for Q in self.Qs),
                tuple(xp.asarray(Q.T.copy()) for Q in self.Qs),
                xp.asarray(self.d), xp.asarray(self.G), xp.asarray(self.H))

    def solve(self, packed, v, xp):
        """Apply the inverse as rotate, scale, and rotate back."""
        Q, QT, d, G, H = packed
        f = _rotate(v.reshape(self.shape), QT, xp).reshape(-1)
        g = d * f
        if G.shape[1]:
            g = g + G @ (H.T @ f)
        return _rotate(g.reshape(self.shape), Q, xp).reshape(-1)

    def diagonal(self):
        """Return the inverse's diagonal without forming the inverse."""
        out = _rotate(self.d.reshape(self.shape),
                      [Q ** 2 for Q in self.Qs], np).reshape(-1)
        for m in range(self.G.shape[1]):
            g = _rotate(self.G[:, m].reshape(self.shape), self.Qs, np).reshape(-1)
            h = _rotate(self.H[:, m].reshape(self.shape), self.Qs, np).reshape(-1)
            out = out + g * h
        return out

    def resistances(self, ax, edges):
        """Effective resistance of each product edge along axis ``ax``."""
        ka = self.shape[ax]
        other = [s for b, s in enumerate(self.shape) if b != ax]
        rest = int(np.prod(other)) if other else 1
        p, q = np.array([e[0] for e in edges]), np.array([e[1] for e in edges])
        delta = self.Qs[ax][p] - self.Qs[ax][q]
        Qo = [Q for b, Q in enumerate(self.Qs) if b != ax]

        def collapse(vec, w):
            T = np.moveaxis(vec.reshape(self.shape), ax, 0).reshape(ka, rest)
            return (w @ T).reshape(len(edges), *other)

        r = _rotate(collapse(self.d, delta ** 2),
                    [Q ** 2 for Q in Qo], np, skip=1)
        r = r.reshape(len(edges), rest)
        for m in range(self.G.shape[1]):
            g = _rotate(collapse(self.G[:, m], delta), Qo, np, skip=1)
            h = _rotate(collapse(self.H[:, m], delta), Qo, np, skip=1)
            r = r + g.reshape(len(edges), rest) * h.reshape(len(edges), rest)
        return r

    def dense(self):
        """Materialise the inverse for regression tests only."""
        Q = np.array([[1.0]])
        for q in self.Qs:
            Q = np.kron(Q, q)
        return Q @ (np.diag(self.d) + self.G @ self.H.T) @ Q.T
