"""Reproduce the continuous-time pilot from the repository root with python -m."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .ctint import Simulation


def run_chain(settings):
    cells, beta, q, seed = settings
    sampler = Simulation(cells, beta, seed, q=q)
    samples = sampler.sample(warmup=800, measurements=4000, steps=100, twist=0.1)
    # Keep contiguous batches so that drifts within a chain remain visible.
    return [(cells, beta, q, seed, batch, *values)
            for batch, values in enumerate(samples.reshape(20, 200, 5).mean(axis=1))]


if __name__ == "__main__":
    jobs = [(cells, beta, q, seed)
            for cells, beta, q in ((1, 1.3, 3), (2, 1.3, 3), (2, 1.3, 1), (2, 2.0, 3))
            for seed in (421, 422, 423, 424)]
    destination = Path(__file__).with_name("ctint_batches.csv")
    with ProcessPoolExecutor(max_workers=4) as pool, destination.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("cells", "beta", "q", "seed", "batch", "order_U", "order_d",
                         "order_q", "coflow", "counterflow"))
        for rows in pool.map(run_chain, jobs):
            writer.writerows(rows)
            out.flush()
            print(rows[0][:4], np.round(np.mean([r[-5:] for r in rows], axis=0), 4), flush=True)
