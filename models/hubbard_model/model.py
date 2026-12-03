import numpy as np
from scipy.linalg import expm

from afqmc.model import Model

"""
Our Hubbard Model Hamiltonian contains an hopping term K and a repulsive term V. 
The repulsive term after HS transformation will give rise to a diagonal matrix dependent
on the auxiliary field X. The auxiliary field X have dimensions M x L^2, where M
is the number of imaginary time slices that we have M = beta / Delta_tau.

In this file we will define the hopping matrix K, the half exponential of the hopping matrix T,
the exponential of the repulsive term V_l_sigma and the B_l_sigma matrix which is the
product of the half exponential of the hopping matrix and the exponential of the repulsive term.

We will them use these matrices to construct the Green's function and the weight of a given configuration of the auxiliary field X.
"""

class HubbardModel(Model):
    """
    Half-filled repulsive Hubbard model on a periodic square lattice.
    This class will contain the parameters of the Hubbard model,
    and the matrices that we will use to calculate the Green's function
    and the weight of a given configuration of the auxiliary field X.
    """
    def __init__(self, lattice, t=1.0, U=4.0, dtau=0.1):
        self.lattice = lattice
        self.N = lattice.N
        self.t = t
        self.U = U
        self.dtau = dtau
        self.sectors = (+1, -1)  # spin up and spin down

        self.T = expm(-0.5 * dtau * self.hopping_matrix())
        self.lam = np.arccosh(np.exp(dtau * U / 2))

    def hopping_matrix(self):
        """
        Let i and j correspond to lattice sites, not lattice coordinates. 
        Then for the single particle matrix we have that k_ij = -t if i and j
        are nearest neighbours and zero otherwise, where k is a N_s x N_s matrix
        with N_s = L^2 for a square lattice. Since the number of rows and columns of
        k is N_s, it is easiest if we enumerate the 2d lattice sites.
        We will use the enumeration i = x + yL.
        """
        k = np.zeros((self.N, self.N)) 

        for i, j in self.lattice.bonds:
            k[i, j] = -self.t
            k[j, i] = -self.t
        return k

    def initial_field(self, M, rng):
        """Create one initial Ising Auxiliery field value per time slice and lattice site."""
        return rng.choice([-1, 1], size=(M, self.N))

    def field_factors(self, x, sigma):
        """Diagonal entries of V for one time slice and electron spin. 
        This takes a slice x = X[l] and returns V_{l, sigma} in the model.
        """
        return np.exp(sigma * self.lam * x)

    def factor(self, i, x, sigma):
        """One local field factor, identity plus v at entry (i, i)."""
        v = np.expm1(sigma * self.lam * x)
        return i, i, v

    def propose(self, i, x, rng):
        """Describe a flip of the field at site i, currently equal to x."""
        new_x = -x
        changes = {}

        for sigma in self.sectors:
            delta = np.expm1(sigma * self.lam * (new_x - x))
            changes[sigma] = (i, i, delta)

        field_weight_ratio = 1.0
        return new_x, changes, field_weight_ratio
