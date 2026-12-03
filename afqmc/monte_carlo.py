from __future__ import annotations
import numpy as np
from scipy.linalg import expm

"""
In this file we will define the monte carlo step of the auxiliary field quantum monte carlo algorithm.
We will propose a new configuration of the auxiliary field X, by flipping a single element of the auxiliary field X,
and accept or reject it based on the weight of the new configuration.
"""

class MonteCarloGreen:
    """
    This class will contain the same monte carlo step as the MonteCarloDeterminant class, 
    but rather than updating with the weight calculated from the determinant,
    we will make use of the Green function and matrix identities for small updates
    to calculate the wight of the new configuration. This is more efficient than calculating the weight from scratch.
    The Green function will also be updated after each accepted flips.
    """

    def __init__(self, X, model, rng=None):
        self.rng = np.random.default_rng(rng)
        self.model = model
        self.X = X
        self.M, self.N = X.shape
    
        # Full kinetic step for the greenfunction update
        self.F = model.T @ model.T
        self.F_inv = np.linalg.inv(self.F)

        self.G = {s: self.rebuild_green(s) for s in model.sectors}

    def rebuild_green(self, sector):
        """G just after the last field of the last slice."""
        identity = np.eye(self.F.shape[0])
        P = identity.copy()

        for l in range(self.M):
            P = self.F @ P

            for k, x in enumerate(self.X[l]):
                factor = self.model.factor(k, x, sector)
                if factor is not None:
                    a, b, v = factor
                    P[a, :] += v * P[b, :]

        return np.linalg.solve(identity + P, identity)

    def advance_field(self, k, x, sector):
        """Move G past the current local factor: G <- D G D^-1."""
        factor = self.model.factor(k, x, sector)
        if factor is None:
            return

        a, b, v = factor
        G = self.G[sector]

        # Left multiplication by D changes one row.
        G[a, :] += v * G[b, :]

        # Right multiplication by D^-1 changes one column.
        inverse_change = -v / (1 + v) if a == b else -v
        G[:, b] += inverse_change * G[:, a]

    def flip(self, l, k):
        new_x, changes, field_ratio = self.model.propose(k, self.X[l, k], self.rng)

        total_ratio = field_ratio
        sector_ratios = {}

        for sector, (a, b, delta) in changes.items():
            r = self.determinant_ratio(self.G[sector], a, b, delta)
            sector_ratios[sector] = r
            total_ratio *= r

        if self.rng.random() >= min(1.0, total_ratio):
            return False

        for sector, (a, b, delta) in changes.items():
            self.G[sector] = self.update_green(
                self.G[sector], a, b, delta, sector_ratios[sector]
            )

        self.X[l, k] = new_x
        return True

    def sweep(self):
        accepted = 0

        for l in range(self.M):
            for sector in self.G:
                self.G[sector] = self.F @ self.G[sector] @ self.F_inv

            for k, x in enumerate(self.X[l]):
                for sector in self.G:
                    self.advance_field(k, x, sector)

                if self.flip(l, k):
                    accepted += 1

        for sector in self.G:
            self.G[sector] = self.rebuild_green(sector)

        return accepted / self.X.size

    def update_green(self, G, a, b, delta, ratio):
        """Update G after accepting a change at matrix entry (a, b)."""
        column = G[:, a]
        row = -G[b, :]
        row[b] += 1.0                  # row b of (I - G)

        return G - (delta / ratio) * np.outer(column, row)

    def determinant_ratio(self, G, a, b, delta):
        """Determinant ratio for a change delta at entry (a, b)."""
        return 1.0 + delta * (float(a == b) - G[b, a])
