"""The full-determinant Hubbard sampler, handy for small-lattice checks."""

import numpy as np
from scipy.linalg import expm


class MonteCarloDeterminant:
    def __init__(self, M, beta, X, model):
        self.M = M
        self.N = model.lattice.n_sites
        self.beta = beta
        self.dtau = beta / M
        self.model = model
        self.prepared = model.prepare(self.dtau)
        self.X = X
        self.T = expm(-0.5 * self.dtau * model.hopping_matrix())
        self.dim = M * self.N
        self.current_log_weight, self._current_P_up, self._current_P_down = self.weight(X)

    def V_l_sigma(self, X, l, sigma):
        return np.diag(self.prepared.diagonal(X[l], sigma))

    def B_l_sigma(self, X, l, sigma):
        return self.T @ self.V_l_sigma(X, l, sigma) @ self.T

    def P_l_sigma(self, X, l, sigma):
        product = np.eye(self.N)
        for j in range(l + 1):
            product = self.B_l_sigma(X, j, sigma) @ product
        return product

    def weight(self, X):
        identity = np.eye(self.N)
        up = self.P_l_sigma(X, self.M - 1, 1)
        down = self.P_l_sigma(X, self.M - 1, -1)
        sign_up, log_up = np.linalg.slogdet(identity + up)
        sign_down, log_down = np.linalg.slogdet(identity + down)
        if sign_up * sign_down < 0:
            raise ValueError("Negative total Hubbard determinant weight")
        return log_up + log_down, up, down

    def flip(self):
        l = np.random.randint(self.M)
        i = np.random.randint(self.N)
        proposed = self.X.copy()
        proposed[l, i] *= -1
        log_weight, up, down = self.weight(proposed)
        if np.log(np.random.random()) < min(0, log_weight - self.current_log_weight):
            self.X[l, i] = proposed[l, i]
            self.current_log_weight = log_weight
            self._current_P_up, self._current_P_down = up, down
            return True
        return False

    def sweep(self):
        for _ in range(self.dim):
            self.flip()


class RuntimeDeterminant:
    def __init__(self, model, M, beta):
        self.model = model
        self.M = M
        self.N = model.lattice.n_sites
        self.beta = beta
        self.X = self.initialize_auxiliary_field()
        self.MC = MonteCarloDeterminant(M, beta, self.X, model)
        self.densitys = []
        self.double_occupancies = []

    def initialize_auxiliary_field(self):
        return np.random.choice([-1, 1], size=(self.M, self.N))

    def green_function(self):
        identity = np.eye(self.N)
        return (np.linalg.inv(identity + self.MC._current_P_up),
                np.linalg.inv(identity + self.MC._current_P_down))

    def observable(self):
        up, down = self.green_function()
        n_up, n_down = 1 - np.diag(up), 1 - np.diag(down)
        return np.mean(n_up + n_down), np.mean(n_up * n_down)

    def run(self, thermalization, measure):
        for _ in range(thermalization):
            self.MC.sweep()
        for _ in range(measure):
            self.MC.sweep()
            density, double_occupancy = self.observable()
            self.densitys.append(density)
            self.double_occupancies.append(double_occupancy)
