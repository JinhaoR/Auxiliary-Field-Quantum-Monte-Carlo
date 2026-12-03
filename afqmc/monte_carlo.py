import numpy as np
from scipy.linalg.blas import dger, zgeru

from .stabilization import green_from_blocks


class MonteCarloGreen:
    """Local field updates with periodic reconstruction of the equal-time Green matrices."""

    def __init__(self, X, model, rng=None, rebuild_interval=5):
        self.rng = np.random.default_rng(rng)
        self.model = model
        self.X = X
        self.M, self.N = X.shape
        if rebuild_interval < 1:
            raise ValueError("rebuild_interval must be positive")
        self.groups = [range(i, min(i + rebuild_interval, self.M))
                       for i in range(0, self.M, rebuild_interval)]
    
        # Full kinetic step for the greenfunction update
        self.F = model.T @ model.T
        self.F_inv = np.linalg.inv(self.F)

        self._blocks = {}
        self.G = {s: self.rebuild_green(s) for s in model.sectors}
        self._ger = zgeru if np.iscomplexobj(self.F) else dger

    def block_product(self, sector, group):
        P = np.eye(len(self.F))
        for l in group:
            P = self.F @ P

            for k, x in enumerate(self.X[l]):
                factor = self.model.factor(k, x, sector)
                if factor is not None:
                    a, b, v = factor
                    P[a, :] += v * P[b, :]

        return P

    def rebuild_green(self, sector):
        """Refresh all blocks and return G at the end of the last slice."""
        blocks = [self.block_product(sector, group) for group in self.groups]
        self._blocks[sector] = blocks
        return green_from_blocks(blocks)

    def _checkpoint_green(self, sector, i):
        # Only the just-visited group has changed since the preceding checkpoint.
        blocks = self._blocks[sector]
        blocks[i] = self.block_product(sector, self.groups[i])
        # At the cut after group i, the next group acts first. Wrap around the
        # time axis so that group i acts last in the ordered product.
        return green_from_blocks(blocks[i+1:] + blocks[:i+1])

    def advance_field(self, k, x, sector):
        """Move G past the current local factor: G <- D G D^-1."""
        factor = self.model.factor(k, x, sector)
        if factor is None:
            return

        a, b, v = factor
        G = self.G[sector]

        if a == b:
            scale = 1 + v
            if scale == 0:
                raise np.linalg.LinAlgError(f"Singular field factor at field {k}, sector {sector}")
            G[a, :] *= scale
            G[:, a] /= scale
            return

        # A shear changes one row on the left and one column on the right.
        G[a, :] += v * G[b, :]
        G[:, b] -= v * G[:, a]

    def flip(self, l, k):
        new_x, changes, field_ratio = self.model.propose(k, self.X[l, k], self.rng)

        total_ratio = field_ratio
        sector_ratios = {}

        for sector, (a, b, delta) in changes.items():
            r = self.determinant_ratio(self.G[sector], a, b, delta)
            sector_ratios[sector] = r
            total_ratio *= r

        if not np.isfinite(total_ratio) or total_ratio.imag != 0 or total_ratio.real < 0:
            raise FloatingPointError(f"Invalid combined ratio {total_ratio} at slice {l}, field {k}")
        if total_ratio == 0 and field_ratio != 0 and all(sector_ratios.values()):
            raise FloatingPointError(f"Combined ratio underflow at slice {l}, field {k}")
        if self.rng.random() >= total_ratio.real:
            return False

        for sector, (a, b, delta) in changes.items():
            self.G[sector] = self.update_green(
                self.G[sector], a, b, delta, sector_ratios[sector]
            )

        self.X[l, k] = new_x
        return True

    def sweep(self):
        accepted = 0

        for i, group in enumerate(self.groups):
            for l in group:
                for sector in self.G:
                    self.G[sector] = self.F @ self.G[sector] @ self.F_inv

                for k, x in enumerate(self.X[l]):
                    for sector in self.G:
                        self.advance_field(k, x, sector)
                    if self.flip(l, k):
                        accepted += 1

            for sector, propagated in self.G.items():
                rebuilt = self._checkpoint_green(sector, i)
                error = np.max(np.abs(propagated - rebuilt)) / max(1., np.max(np.abs(rebuilt)))
                if not np.isfinite(error) or error > 1e-8:
                    raise FloatingPointError(
                        f"Green drift {error:.3g} at slice {group.stop-1}, sector {sector}; "
                        "retry the run with a shorter rebuild_interval")
                self.G[sector] = rebuilt

        return accepted / self.X.size

    def update_green(self, G, a, b, delta, ratio):
        """Update G after accepting a change at matrix entry (a, b)."""
        column = G[:, a].copy()
        row = -G[b, :]
        row[b] += 1.0                  # row b of (I - G)

        # G.T gives BLAS a column-major view. Updating it with outer(row, column)
        # applies outer(column, row) to G. Copying the column avoids aliasing G.
        return self._ger(-delta / ratio, row, column, a=G.T, overwrite_a=1).T

    def determinant_ratio(self, G, a, b, delta):
        """Determinant ratio for a change delta at entry (a, b)."""
        return 1.0 + delta * (float(a == b) - G[b, a])
