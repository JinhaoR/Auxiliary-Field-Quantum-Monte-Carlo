from __future__ import annotations
from model import HubbardModel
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

    def __init__(self, X, model):
        self.model = model
        self.X = X
        self.M, self.N = X.shape
    
        # Full kinetic step for the greenfunction update
        self.F = model.T @ model.T
        self.F_inv = np.linalg.inv(self.F)

        self.G = {}
        for sector in model.sectors:
            self.G[sector] = self.cyclic_green(0, sector)

    def sweep(self):
        """
        Perform a single monte carlo sweep over the auxiliary field X.
        We will propose a new configuration of the auxiliary field X, by flipping a single element of the auxiliary field X,
        and accept or reject it based on the weight of the new configuration. 
        The sweep function will do M x N flips. For our Green function implementation, 
        we will visit each imaginary time slice sequentially and perform N flips for each time slice.
        Then we will propagate the Green's function to the next time slice and repeat the process.
        The function returns the acceptance rate of the flips.
        """

        self.G_up = self.cyclic_green(0, 1)
        self.G_down = self.cyclic_green(0, -1)

        accepted_flips = 0
        for l in range(self.M):
            for i in range(self.N):
                if self.flip(l, i):
                    accepted_flips += 1

            # Propagate the Green's function to the next time slice
            if l < self.M - 1:
                self.G_up = self.propage_green(self.G_up, l + 1, 1)
                self.G_down = self.propage_green(self.G_down, l + 1, -1)
        return accepted_flips / (self.M * self.N)

    def flip(self, l, i):
        """
        Perform a single monte carlo flip over the auxiliary field X.
        We will propose a new configuration of the auxiliary field X, by flipping a single element of the auxiliary field X,
        and accept or reject it based on the weight of the new configuration. 
        The flip function will do one flip.
        """
        s = self.X[l, i]

        delta_up = np.expm1(-2 * self.lam * s)
        delta_down = np.expm1(2 * self.lam * s)

        r_up = 1.0 + delta_up * (1.0 - self.G_up[i, i])
        r_down = 1.0 + delta_down * (1.0 - self.G_down[i, i])

        ratio = r_up * r_down

        if np.random.random() < min(1, ratio):
            # Accept the new configuration
            self.G_up = self.update_green(self.G_up, i, delta_up, r_up)
            self.G_down = self.update_green(self.G_down, i, delta_down, r_down)
            self.X[l, i] = -s

            return True
        return False

    def update_green(self, G, i, delta, r):
        column = G[:, i].copy()

        row = -G[i, :].copy()
        row[i] += 1.0

        return G - (delta / r) * np.outer(column, row)

    def propage_green(self, G, l_next, sigma):
        """
        Propagate the Green's function from time slice l to l+1 for a given spin sigma.
        """
        v = np.exp(sigma * self.lam * self.X[l_next])

        middle = self.F @ G @ self.F_inv
        return v[:, None] * middle / v[None, :]

    def cyclic_green(self, l, sigma):
        """
        Return the Green's function at time slice l for a given spin sigma.
        This will be used for initialization as well as recalibration of the 
        Green's function after a number of flips to avoid numerical instabilities.
        It will not be used for every proposed flip.
        """
        P = np.eye(self.N)

        order = list(range(l + 1, self.M)) + list(range(0, l + 1))

        for j in order:
            V = self.V_l_sigma(self.X, j, sigma)
            A = V @ self.F
            P = A @ P

        return np.linalg.inv(np.eye(self.N) + P)

    def determinant_ration(self, l, i, sigma):
        G = self.cyclic_green(l, sigma)
        s = self.X[l, i]
        delta = np.expm1(-2 * sigma * self.lam * s)
        return 1.0 + delta * (1.0 - G[i, i])

    def T(self):
        """
        Return the half exponential matrix of the hopping matrix in the symmetric Trotter approximation.
        Since the hopping matrix is non diagonal, this is non trivial. We will therefore use scipy.linalg 
        function expm to calculate it. Since the hopping matrix is a constant matrix, we can calculate it once and store it for later use.
        """
        k = self.model.hopping_matrix()
        return expm(-0.5 * self.dtau * k)

    def V_l_sigma(self, X, l, sigma):
        """
        Return the exponential matrix of the repulsive term at imaginary time slice l after HS transformation 
        with depedence on the Auxiliery field X. Since D_l is already diagonal, taking the exponential is simple.
        """         
        return np.diag(np.exp(sigma * self.lam * X[l]))  

    def B_l_sigma(self, X, l, sigma):
        V = self.V_l_sigma(X, l, sigma)
        return self.T @ V @ self.T

    def P_l_sigma(self, X, l, sigma):
        """
        Return the product of B matrices from 0 to l for a given spin sigma.
        """
        P = np.eye(self.T.shape[0])
        for i in range(l + 1):
            P = self.B_l_sigma(X, i, sigma) @ P
        return P
