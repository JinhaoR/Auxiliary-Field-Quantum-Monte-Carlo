"""The half-filled repulsive Hubbard model and its on-site Ising field."""

from numbers import Integral

import numpy as np
from scipy.linalg import expm

from ..lattice import SquareLattice
from ..monte_carlo import LocalProposal
from ..observables import hubbard_observables


class HubbardModel:
    def __init__(self, lattice=None, t=1.0, U=4.0, *, L=None):
        # Keep HubbardModel(L=...) and the old positional size usable.
        if lattice is None:
            lattice = SquareLattice(8 if L is None else L)
        elif L is not None:
            raise ValueError("Supply either lattice or L")
        elif isinstance(lattice, Integral):
            lattice = SquareLattice(lattice)
        self.lattice = lattice
        self.t = t
        self.U = U

    def hopping_matrix(self):
        hopping = np.zeros((self.lattice.n_sites, self.lattice.n_sites))
        for i, j in self.lattice.bonds:
            hopping[i, j] = hopping[j, i] = -self.t
        return hopping

    def prepare(self, dtau):
        if self.U < 0:
            raise ValueError("This Hubbard decoupling requires repulsive U >= 0")
        signs = self.lattice.sublattice_signs
        if self.U > 0 and self.t != 0 and any(signs[i] == signs[j] for i, j in self.lattice.bonds):
            raise ValueError("Sign-free repulsive Hubbard hopping must connect opposite sublattices")
        return PreparedHubbard(self, dtau)


class PreparedHubbard:
    sectors = (1, -1)

    def __init__(self, model, dtau):
        self.lattice = model.lattice
        self.F = expm(-dtau * model.hopping_matrix())
        self.lam = np.arccosh(np.exp(dtau * model.U / 2))

    def kinetic(self, sector):
        return self.F

    def initial_field(self, n_slices, rng):
        return rng.choice([-1, 1], size=(n_slices, self.lattice.n_sites))

    def diagonal(self, field_slice, sector):
        return np.exp(sector * self.lam * field_slice)

    def propose(self, X, slice_index, i, rng):
        spin = X[slice_index, i]
        changes = {s: (i, np.expm1(-2 * s * self.lam * spin)) for s in self.sectors}
        return LocalProposal(-spin, changes)

    def measure(self, X, greens):
        return hubbard_observables(greens[1], greens[-1], self.lattice.sublattice_signs)
