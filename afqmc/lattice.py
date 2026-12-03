import numpy as np


class SquareLattice:
    """A L x L square lattice with period boundaries."""

    def __init__(self, L):
        self.L = L
        self.N = L * L
        self.bonds = self.build_bonds()

    def site(self, x, y):
        """Convert lattice coordinates to a site index, wrapping at the edges."""
        return (x % self.L) + self.L * (y % self.L)

    def build_bonds(self):
        """Return each nearest-neighbor bond once as a pair of site indices."""
        bonds = set()

        for y in range(self.L):
            for x in range(self.L):
                i = self.site(x, y)
                right = self.site(x + 1, y)
                above = self.site(x, y + 1)

                for j in (right, above):
                    bonds.add((min(i, j), max(i, j)))

        return sorted(bonds)

class HoneycombLattice:
    """Periodic L x L honeycomb lattice of two-site unit cells (L >= 2)."""

    def __init__(self, L):
        self.L = L
        self.N = 2 * L * L
        self.bonds = self.build_bonds()

    def site(self, x, y, sublattice):
        """Return the site index in cell (x, y), with A = 0 and B = 1."""
        cell = (x % self.L) + self.L * (y % self.L)
        return 2 * cell + sublattice

    def build_bonds(self):
        """List the three bonds from each A site to its neighboring B sites."""
        bonds = []

        for y in range(self.L):
            for x in range(self.L):
                a = self.site(x, y, 0)

                bonds.append((a, self.site(x,     y,     1)))
                bonds.append((a, self.site(x - 1, y,     1)))
                bonds.append((a, self.site(x,     y - 1, 1)))

        return bonds