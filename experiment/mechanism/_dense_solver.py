"""Direct solver for the Blowfish policy graph Laplacian.

This deliberately simple implementation builds ``L = P_G P_G.T`` and stores
``L^-1``.  It is practical for the one- and two-way marginals used by this
experiment, but not for larger product domains.
"""
import numpy as np


MAX_CELLS = 7_000


class DenseGraphSolver:
    """Build and invert the grounded Laplacian for one policy graph."""

    def __init__(self, k, source, target, bottom):
        if k > MAX_CELLS:
            raise ValueError(
                f"dense policy solver supports at most {MAX_CELLS:,} cells; "
                f"this marginal has {k:,}")

        # Each ordinary edge column of P_G has +1 at its source and -1 at
        # its target.  A bottom edge has only +1 because bottom is fixed at 0.
        L = np.zeros((k, k), dtype=float)
        np.add.at(L, (source, source), 1.0)

        ordinary = target != bottom
        u, v = source[ordinary], target[ordinary]
        np.add.at(L, (v, v), 1.0)
        np.add.at(L, (u, v), -1.0)
        np.add.at(L, (v, u), -1.0)

        # The inverse is cached because Private-PGM applies it repeatedly.
        self.inverse = np.linalg.inv(L)

    def solve(self, v):
        """Return ``L^-1 @ v``."""
        return self.inverse @ v.reshape(-1)

    def diagonal(self):
        """Return the inverse diagonal used by unbounded sensitivity."""
        return np.diag(self.inverse)

    def resistances(self, source, target):
        """Return exact effective resistance for the requested graph edges."""
        Z = self.inverse
        return (Z[source, source] + Z[target, target]
                - 2.0 * Z[source, target])
