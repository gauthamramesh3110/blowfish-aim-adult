"""Direct solver for the Blowfish policy graph Laplacian.

This deliberately simple implementation builds ``L = P_G P_G.T`` and stores
``L^-1``.  It is practical for the one- and two-way marginals used by this
experiment, but not for larger product domains.
"""
import numpy as np


MAX_CELLS = 7_000


class DenseGraphSolver:
    """Build and invert the grounded Laplacian for one policy graph."""

    def __init__(self, P_G):
        k = P_G.shape[0]
        if k > MAX_CELLS:
            raise ValueError(
                f"dense policy solver supports at most {MAX_CELLS:,} cells; "
                f"this marginal has {k:,}")

        # P_G is sparse, but its grounded Laplacian and inverse are deliberately
        # dense: the inverse is reused on every Private-PGM query application.
        L = (P_G @ P_G.T).toarray()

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
