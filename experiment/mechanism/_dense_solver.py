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
        # With A = P_G^-1, inv(A.T A) = L.  This is AIM's SELECT penalty.
        self.penalty = float(np.sqrt(np.diag(L)).sum())

        # The inverse is cached because Private-PGM applies it repeatedly.
        self.inverse = np.linalg.inv(L)

    def solve(self, v):
        """Return ``L^-1 @ v``."""
        return self.inverse @ v.reshape(-1)

    def sensitivity(self, policy, include_ground):
        """Exact L2 sensitivity over the columns that define neighbours.

        Policy columns are replacement moves.  Ground columns are add/remove
        moves under unbounded privacy, but mathematical anchors only under
        bounded privacy.
        """
        worst = []
        if policy.shape[1]:
            starts = policy.indptr[:-1]
            assert np.all(np.diff(policy.indptr) == 2), "incidence columns"
            source = policy.indices[starts]
            target = policy.indices[starts + 1]
            worst.append(self._resistances(source, target).max())
        if include_ground:
            worst.append(np.diag(self.inverse).max())
        return float(np.sqrt(max(worst, default=0.0)))

    def _resistances(self, source, target):
        """Effective resistance of each requested policy edge."""
        Z = self.inverse
        return (Z[source, source] + Z[target, target]
                - 2.0 * Z[source, target])
