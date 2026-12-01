"""Reproduce the seed means and two-site exact benchmarks in afqmc_pilot.csv."""

import csv
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import expm

from afqmc import run
from check_gate import creation


def one_cell_exact(beta, slices):
    """Thermal trace on one periodic cell with three parallel physical bonds."""
    create = [creation(k) for k in range(8)]
    pair = [create[k] @ create[k + 1] for k in (0, 2, 4, 6)]
    occupied = [c @ c.T for c in create]
    hop = sum(create[k] @ create[k + 2].T for k in (0, 1, 4, 5))
    kinetic = 3 * (hop + hop.T) - 3.1 * sum(occupied)
    attraction = 6 * sum(occupied[k] @ occupied[k + 1] for k in (0, 2, 4, 6))
    a = pair[0] @ pair[1].T
    b = pair[3] @ pair[2].T
    forward = a + b + 3 * a @ b
    if slices:
        dt = beta / slices
        gate = sparse.eye(256) + dt * forward + 0.5 * dt**2 * (forward @ forward)
        link = gate.T @ gate
        gates = link @ link @ link @ sparse.diags(np.exp(dt * attraction.diagonal()))
        step = gates @ expm(dt * kinetic.toarray())
        thermal = np.linalg.matrix_power(step, slices)
    else:
        thermal = expm(beta * (kinetic + attraction + 3 * (forward + forward.T)).toarray())
    thermal /= np.trace(thermal)
    observables = [sum(occupied) / 8, (a + a.T + b + b.T) / 4, (a @ b + (a @ b).T) / 2]
    density, pair_nn, quartet_nn = [np.sum(o.toarray().T * thermal) for o in observables]
    return [density, pair_nn, quartet_nn, pair_nn, quartet_nn]


if __name__ == "__main__":
    cases = [(1, 0.8, m) for m in (8, 16, 32)]
    cases.extend([(2, 0.4, 8), (2, 1.3, 14), (2, 1.3, 26), (2, 2.0, 40)])
    output = Path(__file__).with_name("afqmc_pilot.csv")
    with output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "cells", "beta", "slices", "seed", "warmup", "measure",
                         "density_per_flavor", "pair_nn", "quartet_nn", "pair_far",
                         "quartet_far", "max_green_drift"])
        for m in (0, 8, 16, 32):
            writer.writerow(["exact", 1, 0.8, m, "", "", "", *one_cell_exact(0.8, m), ""])
        for cells, beta, m in cases:
            for seed in (123, 456, 789, 1024):
                samples, drift = run(beta, m, 500, 3000, seed, cells=cells)
                means = samples.mean(axis=0)
                writer.writerow(["AFQMC", cells, beta, m, seed, 500, 3000, *means, drift])
                file.flush()
                print(cells, beta, m, seed, means, flush=True)
