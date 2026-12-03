"""Editable, single-thread benchmark. Run python -m analysis.benchmark."""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import cProfile
import pstats
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np

from afqmc.lattice import SquareLattice
from afqmc.monte_carlo import MonteCarloGreen
from afqmc.runtime import RuntimeGreenFunction
from afqmc.stabilization import green_from_blocks
from analysis.baseline import original_sampler
from models.hubbard_model.model import HubbardModel
from models.hubbard_model.observable import hubbard_observables

L, BETA, M, SEED = 8, 4., 40, 1234
WARMUP, MEASURE, REPEATS = 2, 8, 3


def trial(make_sampler, profile=False):
    start = perf_counter()
    model = HubbardModel(SquareLattice(L), t=1., U=4., dtau=BETA/M)
    with patch("afqmc.runtime.MonteCarloGreen", make_sampler):
        run = RuntimeGreenFunction(model, M, SEED)
    setup = perf_counter() - start
    sites = np.arange(L*L)
    eta = (-1)**(sites % L + sites // L)
    def observe(g):
        return hubbard_observables(g, eta)
    run.run(WARMUP, 0, observe)
    timer = cProfile.Profile()
    if profile:
        timer.enable()
    start = perf_counter()
    run.run(0, MEASURE, observe)
    elapsed = perf_counter() - start
    if profile:
        timer.disable()
        pstats.Stats(timer).strip_dirs().sort_stats("tottime").print_stats(10)
    return setup, elapsed/MEASURE


if __name__ == "__main__":
    old = original_sampler()

    class CachedOuter(MonteCarloGreen):
        advance_field = old.advance_field
        update_green = old.update_green

    class Uncached(CachedOuter):
        def _checkpoint_green(self, sector, i):
            groups = self.groups[i+1:] + self.groups[:i+1]
            return green_from_blocks([self.block_product(sector, group) for group in groups])

    for label, factory in [("original", lambda x, m, rng, interval: old(x, m, rng)),
                           ("stabilized, uncached", Uncached),
                           ("cached blocks, original local updates", CachedOuter),
                           ("stabilized, optimized", MonteCarloGreen)]:
        setup, repeat = zip(*(trial(factory) for _ in range(REPEATS)))
        print(label, "median setup/sweep (s)", median(setup), median(repeat),
              "sweep trials", repeat, flush=True)
    for label, factory in (("uncached", Uncached), ("optimized", MonteCarloGreen)):
        print("Profile:", label)
        trial(factory, profile=True)
