"""Contiguous-interval views of a marginal over its ordered attributes.

The range view replaces each listed ordered axis of a marginal with every
contiguous interval of that axis and keeps all other cells. With two ordered
axes the queries are rectangles. It is a fixed public linear operator, so the
same code serves private selection and later evaluation.
"""
import math

import numpy as np


def _axes(axes):
    return (axes,) if isinstance(axes, (int, np.integer)) else tuple(axes)


def intervals(size):
    """Half-open bounds ``[lo, hi)`` of every contiguous interval."""
    return np.triu_indices(size + 1, k=1)


def interval_matrix(size):
    """Rows are indicator vectors of every contiguous interval."""
    lo, hi = intervals(size)
    cells = np.arange(size)
    return ((cells >= lo[:, None]) & (cells < hi[:, None])).astype(float)


def view(values, axes):
    """Interval sums along each of ``axes``; interval axes replace them."""
    values = np.asarray(values, dtype=float)
    for axis in _axes(axes):
        pad = [(0, 0)] * values.ndim
        pad[axis] = (1, 0)
        cumulative = np.cumsum(np.pad(values, pad), axis=axis)
        lo, hi = intervals(values.shape[axis])
        values = np.take(cumulative, hi, axis=axis) - np.take(cumulative, lo, axis=axis)
    return values


def combinations(shape, axes):
    return int(np.prod([len(intervals(shape[axis])[0]) for axis in _axes(axes)]))


def l1(difference, axes):
    """Mean over interval combinations of the L1 norm over the remaining cells."""
    shape = np.shape(difference)
    return float(np.abs(view(difference, axes)).sum() / combinations(shape, axes))


def operator(shape, axes):
    """Dense matrix whose rows are the range-view queries on C-order cells."""
    cells = int(np.prod(shape))
    basis = np.eye(cells).reshape((cells, *shape))
    return view(basis, tuple(axis + 1 for axis in _axes(axes))).reshape(cells, -1).T


def penalty(shape, axes, covariance=None):
    """``Σ_rows sqrt(qᵀ Σ q) / n_combinations`` for unit-scale cell noise ``Σ``.

    Dense reference implementation. ``covariance=None`` means independent unit
    noise on every cell.
    """
    rows = operator(shape, axes)
    if covariance is None:
        energy = np.einsum("ij,ij->i", rows, rows)
    else:
        energy = np.einsum("ij,ij->i", rows @ covariance, rows)
    return float(np.sqrt(energy).sum() / combinations(shape, axes))


def laplacian(size, theta):
    """Laplacian of one attribute's threshold graph; ``None`` means complete."""
    radius = size - 1 if theta is None else theta
    index = np.arange(size)
    adjacent = (np.abs(index[:, None] - index[None, :]) <= radius) & (index[:, None] != index[None, :])
    return np.diag(adjacent.sum(axis=1)).astype(float) - adjacent


def separable_penalty(shape, axes, radii=None, anchored=True):
    """Same quantity as ``penalty`` without forming the dense operator.

    ``radii=None`` gives independent unit cell noise (direct counts). Otherwise
    the cell covariance is the grounded Cartesian-product Laplacian
    ``Σ_k L_k ⊗ I + e_0 e_0ᵀ`` used by the bounded policy transform, where
    ``radii[k]`` is the threshold of axis ``k`` (``None`` for complete).
    Every query row is a product of one row per axis, so its energy is
    ``Σ_k e_k Π_{j≠k} n_j + q_0²`` with ``n = aᵀa`` and ``e = aᵀ L a``.
    """
    axes = set(_axes(axes))
    factors = [interval_matrix(size) if axis in axes else np.eye(size)
               for axis, size in enumerate(shape)]
    squared = [np.einsum("ij,ij->i", a, a) for a in factors]

    def outer(vectors):
        result = np.ones(())
        for vector in vectors:
            result = np.multiply.outer(result, vector)
        return result

    if radii is None:
        energy = outer(squared)
    else:
        energy = np.zeros(tuple(len(a) for a in factors))
        for k, (a, size) in enumerate(zip(factors, shape)):
            edge = np.einsum("ij,ij->i", a @ laplacian(size, radii[k]), a)
            energy += outer([edge if j == k else squared[j] for j in range(len(shape))])
        if anchored:
            energy += outer([a[:, 0] for a in factors]) ** 2
    return float(np.sqrt(energy).sum() / combinations(shape, axes))


def expected_l1_factor(sensitivity, view_penalty):
    """Expected L1 per unit Gaussian scale: ``sqrt(2/π) · Δ · penalty``."""
    return math.sqrt(2 / math.pi) * sensitivity * view_penalty
