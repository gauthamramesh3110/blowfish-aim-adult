"""Public Gaussian strategy optimization under an unchanged Blowfish graph.

Search a finite family of noise covariances interpolating graph noise and
isotropic cell noise. Calibrate the actual query operator on every protected
edge. No counts, fitted errors, or evaluation data enter this module.
"""
from functools import cache
import itertools

import numpy as np
from scipy.linalg import eigh

from experiment.mechanism import policy


MIXES = (0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)


def range_readouts(shape, ordered):
    """Public interval counts of each ordered axis, lifted to this marginal."""
    cells = int(np.prod(shape))
    grid = np.indices(shape)
    groups = {}
    for axis in ordered:
        for lo in range(shape[axis]):
            for hi in range(lo + 1, shape[axis] + 1):
                width = hi - lo
                group = (axis, '1-2' if width <= 2 else '3-5' if width <= 5
                         else '6-10' if width <= 10 else '11-20' if width <= 20
                         else '>20')
                groups.setdefault(group, []).append(
                    ((grid[axis] >= lo) & (grid[axis] < hi)).reshape(cells))
    return {key: np.asarray(rows, dtype=float) for key, rows in groups.items()}


class Strategy:
    """A whitened, exactly calibrated linear Gaussian measurement."""

    def __init__(self, clique, shape, radii, relation, ordered,
                 range_guard=1.1, range_weight=0.15, residual=False):
        self.clique, self.shape, self.relation = clique, shape, relation
        self.cells = int(np.prod(shape))
        if range_guard < 1 or not 0 <= range_weight <= 1:
            raise ValueError('invalid public range guard or objective weight')
        if self.cells > policy.MAX_CELLS:
            raise ValueError('strategy exceeds the dense policy solver limit')
        edges = policy.incidence(shape, radii)
        laplacian = (edges @ edges.T).toarray()
        if relation == 'unbounded':
            laplacian += np.eye(self.cells)
        elif relation != 'bounded':
            raise ValueError('unknown neighbor relation')
        if residual:
            # Explicit orthogonal complement of the constant and one-way tables.
            # Warm-start measurements already span those directions.
            grid = np.indices(shape).reshape(len(shape), self.cells)
            residual_projector = np.eye(self.cells) + (len(shape)-1) / self.cells
            for axis, size in enumerate(shape):
                residual_projector -= (grid[axis,:,None] == grid[axis,None,:]) * (size/self.cells)
            ranks, basis = eigh(residual_projector)
            basis = basis[:, ranks > .5]
            if basis.shape[1] == 0:
                raise ValueError('residual strategy requires at least two nontrivial axes')
            eigenvalues, reduced_vectors = eigh(basis.T @ laplacian @ basis)
            eigenvectors = basis @ reduced_vectors
        else:
            eigenvalues, eigenvectors = eigh(laplacian)
        keep = eigenvalues > max(1e-10, eigenvalues.max() * 1e-12)
        values, vectors = eigenvalues[keep], eigenvectors[:, keep]
        # Under bounded adjacency, the missing constant is public row count.
        starts = edges.indptr[:-1]
        source = edges.indices[starts]
        target = edges.indices[starts + 1]
        edge_squares = (vectors[source] - vectors[target]) ** 2
        readouts = range_readouts(shape, ordered)
        range_squares = {key: (rows @ vectors) ** 2
                         for key, rows in readouts.items()}
        cell_squares = vectors ** 2
        scale = float(np.mean(values))
        records = []
        baseline_ranges = None
        best = None
        for mix in MIXES:
            covariance_eigenvalues = (1 - mix) * values / scale + mix
            inverse_eigenvalues = 1 / covariance_eigenvalues
            sensitivity2 = float((edge_squares @ inverse_eigenvalues).max())
            if relation == 'unbounded':
                sensitivity2 = max(sensitivity2,
                                   float((cell_squares @ inverse_eigenvalues).max()))
            calibrated = sensitivity2 * covariance_eigenvalues
            cell_sd = np.sqrt(np.maximum(cell_squares @ calibrated, 0))
            ranges = {key: float(np.sqrt(np.maximum(rows @ calibrated, 0)).mean())
                      for key, rows in range_squares.items()}
            if baseline_ranges is None:
                baseline_ranges = ranges
            ratios = [value / baseline_ranges[key]
                      for key, value in ranges.items() if baseline_ranges[key] > 1e-8]
            worst_range = max(ratios, default=1.0)
            range_loss = np.mean(list(ranges.values())) if ranges else cell_sd.mean()
            loss = (1 - range_weight) * cell_sd.mean() + range_weight * range_loss
            feasible = worst_range <= range_guard + 1e-9
            records.append({'mix': mix, 'loss': float(loss),
                            'cell_sd_mean': float(cell_sd.mean()),
                            'worst_range_ratio': float(worst_range),
                            'feasible': bool(feasible)})
            if feasible and (best is None or loss < best[0]):
                best = (loss, mix, sensitivity2, covariance_eigenvalues,
                        float(cell_sd.sum()), worst_range)
        _, self.mix, sensitivity2, chosen, cell_sum, self.range_ratio = best
        self.matrix = vectors.T / np.sqrt(chosen)[:, None]
        self.sensitivity = float(np.sqrt(sensitivity2))
        self.penalty = cell_sum / self.sensitivity
        self.search = records
        self.residual = residual
        self.reconstruction = vectors * np.sqrt(chosen)[None, :]
        self.covariance = (vectors * (sensitivity2 * chosen)[None, :]) @ vectors.T

    def transform(self, marginal):
        return self.matrix @ np.asarray(marginal).reshape(-1)


@cache
def _strategy(clique, shape, radii, relation, ordered, range_guard, range_weight, residual):
    return Strategy(clique, shape, radii, relation, ordered, range_guard, range_weight, residual)


def optimize(clique, domain, thresholds, relation='bounded',
             range_guard=1.1, range_weight=0.15, residual=False):
    clique = tuple(clique)
    return _strategy(clique, domain.shape(clique),
                     tuple(thresholds.get(name) for name in clique), relation,
                     tuple(i for i, name in enumerate(clique) if domain.bin(name)),
                     range_guard, range_weight, residual)
