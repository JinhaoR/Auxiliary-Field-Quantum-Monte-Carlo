import unittest
from unittest.mock import Mock

import numpy as np

from afqmc.lattice import SquareLattice
from afqmc.models import HubbardModel
from afqmc.monte_carlo import LocalProposal, MonteCarloGreen
from afqmc.reference import MonteCarloDeterminant
from afqmc.runtime import RuntimeGreenFunction, TimeGrid


class GreenTests(unittest.TestCase):
    def test_interacting_flip_and_propagation(self):
        rng = np.random.default_rng(42)
        grid = TimeGrid(beta=1.0, n_slices=7)
        model = HubbardModel(SquareLattice(2), U=4)
        prepared = model.prepare(grid.dtau)
        X = prepared.initial_field(grid.n_slices, rng)
        draws = Mock()
        sampler = MonteCarloGreen(prepared, X, draws)
        reference = MonteCarloDeterminant(grid.n_slices, grid.beta, X.copy(), model)

        for l in range(grid.n_slices):
            i = l % model.lattice.n_sites
            proposed = X.copy()
            proposed[l, i] *= -1
            old_log_weight = reference.weight(X)[0]
            new_log_weight = reference.weight(proposed)[0]
            exact = np.exp(new_log_weight - old_log_weight)
            move = prepared.propose(X, l, i, rng)
            fast = np.prod([1 + delta * (1 - sampler.greens[s][j, j])
                            for s, (j, delta) in move.changes.items()])
            self.assertAlmostEqual(fast, exact, places=11)
            if exact < 1:
                # Put the draw just above the threshold and check rejection is atomic.
                before = X.copy()
                greens_before = {s: G.copy() for s, G in sampler.greens.items()}
                draws.random.return_value = (1 + exact) / 2
                self.assertFalse(sampler.flip(i))
                np.testing.assert_array_equal(X, before)
                for s in prepared.sectors:
                    np.testing.assert_array_equal(sampler.greens[s], greens_before[s])
            draws.random.return_value = 0.0
            self.assertTrue(sampler.flip(i))
            np.testing.assert_array_equal(X, proposed)
            for s in prepared.sectors:
                np.testing.assert_allclose(sampler.greens[s], sampler.cyclic_green(l, s), atol=1e-12)
            sampler.propagate()
            for s in prepared.sectors:
                expected = sampler.cyclic_green((l + 1) % grid.n_slices, s)
                np.testing.assert_allclose(sampler.greens[s], expected, atol=1e-12)

    def test_half_filling_on_example_grid(self):
        run = RuntimeGreenFunction(HubbardModel(L=8, U=4), TimeGrid(4, 40), rng=42)
        run.run(thermalization=1, measure=1)
        sampler = run.sampler
        n = 2 - np.diag(sampler.greens[1]) - np.diag(sampler.greens[-1])
        np.testing.assert_allclose(n, 1, atol=1e-10, rtol=0)
        for s in sampler.greens:
            rebuilt = sampler.cyclic_green(39, s)
            np.testing.assert_allclose(sampler.greens[s], rebuilt, atol=1e-10, rtol=0)

    def test_free_hubbard_runtime(self):
        lattice = SquareLattice(2)
        self.assertEqual(len(lattice.bonds), 4)
        model = HubbardModel(lattice, U=0)
        run = RuntimeGreenFunction(model, TimeGrid(1, 4), rng=12)
        run.run(thermalization=1, measure=2)
        results = run.measurements
        np.testing.assert_allclose(results["density"], [1, 1])
        np.testing.assert_allclose(results["double_occupancy"], [0.25, 0.25])
        self.assertEqual(np.shape(results["spin_correlation"]), (2, 4, 4))
        for C, factor in zip(results["spin_correlation"], results["spin_structure_factor"]):
            spatial = lattice.spatial_correlations(C)
            np.testing.assert_allclose(spatial[0, 0], 0.125)
            np.testing.assert_allclose(factor, spatial[0, 0] + spatial[1, 1] - 2 * spatial[0, 1])

    def test_other_model_through_runtime(self):
        # One field changes orbital 1 in a single sector with two orbitals.
        class TwoOrbitalModel:
            sectors = ("fermion",)

            def prepare(self, dtau):
                return self

            def kinetic(self, sector):
                return np.eye(2)

            def initial_field(self, n_slices, rng):
                return np.zeros((n_slices, 1), dtype=int)

            def diagonal(self, field_slice, sector):
                return np.array([1.0, 2.0 ** field_slice[0]])

            def propose(self, X, l, i, rng):
                old = X[l, i]
                new = 1 - old
                return LocalProposal(new, {"fermion": (1, 2.0 ** (new - old) - 1)}, self.correction)

            def measure(self, X, greens):
                return {"occupation": 1 - greens["fermion"][1, 1]}

        model = TwoOrbitalModel()
        run = RuntimeGreenFunction(model, TimeGrid(1, 1), rng=1)
        model.correction = 0.0
        run.run(0, 1)
        model.correction = 1.0
        run.run(0, 1)
        np.testing.assert_allclose(run.measurements["occupation"], [0.5, 2 / 3])
