import numpy as np
from scipy.linalg import expm

from afqmc.model import Model


class CounterflowQuadruplingModel(Model):
    """Two attractive components with pair and counterflow hopping.

    Each sector has one basis state per lattice site. A field column is
    one occurrence of an on-site or directed-bond factor in the README.
    """

    def __init__(self, lattice, t=1.0, U=-6.0, mu=-3.1,
                 d=1.0, q=3.0, dtau=0.05):
        if U > 0 or d <= 0 or q < 0 or dtau <= 0:
            raise ValueError("Use U <= 0, d > 0, q >= 0 and dtau > 0.")
        if any(i == j for i, j in lattice.bonds):
            raise ValueError("Bond fields need two different sites.")

        self.lattice = lattice
        self.N = lattice.N
        self.t, self.U, self.mu = t, U, mu
        self.d, self.q, self.dtau = d, q, dtau
        self.sectors = ((1, +1), (1, -1), (2, +1), (2, -1))
        self.T = expm(-0.5 * dtau * self.hopping_matrix())

        # Every occurrence in the forward/backward ordering is a half-step.
        local_dtau = 0.5 * dtau
        self.onsite_shift = 0.5 * local_dtau * abs(U)
        self.lam = np.arccosh(np.exp(self.onsite_shift))
        self.bond_amplitude = np.sqrt(d * local_dtau + q / d)
        self.bond_probability = d**2 * local_dtau / (d**2 * local_dtau + q)

        self.eta_values = np.array([
            [0, 0], [1, 1], [1, -1], [-1, 1], [-1, -1]
        ])
        p = self.bond_probability
        self.eta_weights = np.array([1 - p, p / 4, p / 4, p / 4, p / 4])
        self.eta_support = np.flatnonzero(self.eta_weights > 0)

        one_pass = [
            ("site", alpha, i, i)
            for alpha in (1, 2)
            for i in range(self.N)
        ]
        for i, j in lattice.bonds:
            one_pass.append(("bond", None, i, j))
            one_pass.append(("bond", None, j, i))

        # Repeated descriptors have independent field values in X.
        self.fields = one_pass + one_pass[::-1]

    def hopping_matrix(self):
        """Use the unshifted chemical potential in the README Hamiltonian."""
        k = -self.mu * np.eye(self.N)
        for i, j in self.lattice.bonds:
            k[i, j] -= self.t
            k[j, i] -= self.t
        return k

    def initial_field(self, M, rng):
        """Draw independent starting fields from their local scalar weights."""
        X = np.empty((M, len(self.fields)), dtype=int)
        site_values = np.array([-1, +1])
        site_weights = 0.5 * np.exp(
            -self.onsite_shift - self.lam * site_values
        )
        site_weights /= site_weights.sum()
        bond_weights = self.eta_weights[self.eta_support]
        bond_weights = bond_weights / bond_weights.sum()

        for field, (kind, _component, _a, _b) in enumerate(self.fields):
            if kind == "site":
                X[:, field] = rng.choice(site_values, size=M, p=site_weights)
            else:
                X[:, field] = rng.choice(self.eta_support, size=M, p=bond_weights)
        return X

    def factor(self, field, x, sector):
        """Return the current factor as I + v E_ab."""
        kind, component, a, b = self.fields[field]
        alpha, _spin = sector
        x = int(x)

        if kind == "site":
            if alpha != component:
                return None
            return a, a, np.expm1(self.onsite_shift + self.lam * x)

        v = self.bond_amplitude * self.eta_values[x, alpha - 1]
        if v == 0:
            return None
        return (a, b, v) if alpha == 1 else (b, a, v)

    def propose(self, field, x, rng):
        """Describe a replacement and its scalar weight ratio."""
        kind, component, a, b = self.fields[field]
        x = int(x)

        if kind == "site":
            new_x = -x
            delta = np.expm1(self.lam * (new_x - x))
            changes = {
                sector: (a, a, delta)
                for sector in self.sectors
                if sector[0] == component
            }
            field_ratio = np.exp(self.lam * (x - new_x))
            return new_x, changes, field_ratio

        # Uniform over the other allowed codes: the proposal is symmetric.
        alternatives = self.eta_support[self.eta_support != x]
        new_x = int(rng.choice(alternatives))
        eta_change = self.eta_values[new_x] - self.eta_values[x]
        changes = {}
        for sector in self.sectors:
            alpha, _spin = sector
            delta = self.bond_amplitude * eta_change[alpha - 1]
            if delta != 0:
                row, col = (a, b) if alpha == 1 else (b, a)
                changes[sector] = (row, col, delta)

        field_ratio = self.eta_weights[new_x] / self.eta_weights[x]
        return new_x, changes, field_ratio