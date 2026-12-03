import numpy as np

from .monte_carlo import MonteCarloGreen


class RuntimeGreenFunction:
    def __init__(self, model, M, seed=None, rebuild_interval=5):
        rng = np.random.default_rng(seed)
        self.X = model.initial_field(M, rng)
        self.MC = MonteCarloGreen(self.X, model, rng, rebuild_interval)
        self.measurements = {}

        # Convert the sampler's Green matrices to the symmetric Trotter cut.
        self.T = model.T
        self.T_inv = np.linalg.inv(self.T)

    def run(self, thermalization, measure, observable):
        for _ in range(thermalization):
            self.MC.sweep()

        for _ in range(measure):
            self.MC.sweep()
            G = self.measurement_greens()

            for name, value in observable(G).items():
                self.measurements.setdefault(name, []).append(value)

    def measurement_greens(self):
        return {
            sector: self.T @ G @ self.T_inv
            for sector, G in self.MC.G.items()
        }
