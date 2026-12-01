from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .monte_carlo import MonteCarloGreen
from .reference import RuntimeDeterminant


@dataclass(frozen=True)
class TimeGrid:
    beta: float
    n_slices: int

    def __post_init__(self):
        if not np.isfinite(self.beta) or self.beta <= 0:
            raise ValueError("beta must be finite and positive")
        if not isinstance(self.n_slices, Integral) or self.n_slices < 1:
            raise ValueError("n_slices must be a positive integer")

    @property
    def dtau(self):
        return self.beta / self.n_slices


class RuntimeGreenFunction:
    def __init__(self, model, time_grid, rng=None):
        self.time_grid = time_grid
        self.model = model.prepare(time_grid.dtau)
        rng = np.random.default_rng(rng)
        X = self.model.initial_field(time_grid.n_slices, rng)
        self.sampler = MonteCarloGreen(self.model, X, rng)
        self.measurements = {}

    def run(self, thermalization, measure):
        """Measure once at the last slice of each sweep after warmup."""
        for _ in range(thermalization):
            self.sampler.sweep()
        for _ in range(measure):
            self.sampler.sweep()
            values = self.model.measure(self.sampler.X, self.sampler.greens)
            for name, value in values.items():
                if isinstance(value, np.ndarray):
                    value = value.copy()
                self.measurements.setdefault(name, []).append(value)
