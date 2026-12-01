"""Equal-time Green functions for local, rank-one field updates."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import qr

from .reference import MonteCarloDeterminant


@dataclass
class LocalProposal:
    """Each affected sector maps to (orbital, new_diagonal / old_diagonal - 1)."""

    value: object
    changes: dict
    correction: float = 1.0


class MonteCarloGreen:
    # Factor long products and refresh propagated Green functions every few slices.
    rebuild_interval = 5

    def __init__(self, model, X, rng):
        self.model = model
        self.X = X
        self.rng = rng
        self.n_slices, self.n_fields = X.shape
        self.kinetic = {sector: model.kinetic(sector) for sector in model.sectors}
        self.kinetic_inv = {s: np.linalg.inv(F) for s, F in self.kinetic.items()}
        self.rebuild(0)

    def cyclic_green(self, slice_index, sector):
        """Start just after the requested slice and end on it, using A = V F."""
        F = self.kinetic[sector]
        identity = np.eye(F.shape[0])
        block = identity
        Q, scale, right = identity, np.ones(len(F)), identity
        for offset in range(1, self.n_slices + 1):
            j = (slice_index + offset) % self.n_slices
            v = self.model.diagonal(self.X[j], sector)
            block = v[:, None] * (F @ block)
            if self.n_slices <= self.rebuild_interval:
                continue
            if offset % self.rebuild_interval == 0 or offset == self.n_slices:
                # Keep the cyclic product as Q @ diag(scale) @ right.
                Q, R, pivots = qr((block @ Q) * scale, pivoting=True)
                scale = np.abs(R.diagonal())
                right = (R / scale[:, None]) @ right[pivots]
                block = identity
        if self.n_slices <= self.rebuild_interval:
            return np.linalg.solve(identity + block, identity)

        # Scale the rows before solving (I + Q @ diag(scale) @ right) G = I.
        lhs_identity = Q.conj().T / np.maximum(scale, 1)[:, None]
        lhs_product = np.minimum(scale, 1)[:, None] * right
        return np.linalg.solve(lhs_identity + lhs_product, lhs_identity)

    def rebuild(self, slice_index):
        self.greens = {s: self.cyclic_green(slice_index, s) for s in self.kinetic}
        self.slice_index = slice_index

    def propagate(self):
        next_slice = (self.slice_index + 1) % self.n_slices
        for sector, G in self.greens.items():
            v = self.model.diagonal(self.X[next_slice], sector)
            middle = self.kinetic[sector] @ G @ self.kinetic_inv[sector]
            self.greens[sector] = v[:, None] * middle / v[None, :]
        self.slice_index = next_slice

    def flip(self, field_index):
        move = self.model.propose(self.X, self.slice_index, field_index, self.rng)
        ratio = move.correction
        sector_ratios = {}
        for sector, (i, delta) in move.changes.items():
            r = 1 + delta * (1 - self.greens[sector][i, i])
            sector_ratios[sector] = r
            ratio = ratio * r

        # A pair of complex sectors can still give a real, positive weight.
        if (not np.isfinite(ratio) or ratio.real < 0
                or abs(ratio.imag) > 1e-10 * abs(ratio)):
            raise ValueError(f"Expected a real nonnegative total weight ratio, got {ratio}")
        if self.rng.random() >= min(1.0, ratio.real):
            return False

        for sector, (i, delta) in move.changes.items():
            if delta != 0:
                G = self.greens[sector]
                row = -G[i, :].copy()
                row[i] += 1
                self.greens[sector] = G - (delta / sector_ratios[sector]) * np.outer(G[:, i], row)
        self.X[self.slice_index, field_index] = move.value
        return True

    def sweep(self):
        # Rebuild at the start of each new pass to clear propagation drift.
        if self.slice_index != 0 or self.n_slices == 1:
            self.rebuild(0)
        accepted = 0
        for l in range(self.n_slices):
            if l and l % self.rebuild_interval == 0:
                self.rebuild(l)
            elif l:
                self.propagate()
            for field_index in range(self.n_fields):
                accepted += self.flip(field_index)
        return accepted / self.X.size
