"""Spatial geometry shared by the models and analysis scripts."""

from dataclasses import dataclass
from functools import cached_property
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class SquareLattice:
    """A periodic square with sites numbered x + L*y."""

    L: int = 8

    def __post_init__(self):
        if not isinstance(self.L, Integral) or self.L < 1:
            raise ValueError("L must be a positive integer")

    @property
    def n_sites(self):
        return self.L**2

    def site(self, x, y):
        return (x % self.L) + self.L * (y % self.L)

    @cached_property
    def bonds(self):
        # On a 2x2 square, opposite directions lead to the same neighbor.
        pairs = set()
        for y in range(self.L):
            for x in range(self.L):
                i = self.site(x, y)
                for j in (self.site(x + 1, y), self.site(x, y + 1)):
                    pairs.add((min(i, j), max(i, j)))
        return sorted(pairs)

    @cached_property
    def sublattice_signs(self):
        sites = np.arange(self.n_sites)
        return (-1) ** (sites % self.L + sites // self.L)

    def spatial_correlations(self, correlations):
        """Average over all starting sites for each displacement [dy, dx]."""
        sites = np.arange(self.n_sites)
        result = np.empty((self.L, self.L), dtype=np.result_type(correlations, float))
        for dy in range(self.L):
            for dx in range(self.L):
                neighbors = self.site(sites % self.L + dx, sites // self.L + dy)
                result[dy, dx] = np.mean(correlations[sites, neighbors])
        return result
