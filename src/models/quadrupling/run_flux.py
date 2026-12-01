"""Reproduce the finite-flux auxiliary-field runs, sampled at zero twist."""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from afqmc import run


def run_chain(job):
    cells, beta, q, slices, seed = job
    warmup, measure = (300, 1200) if cells == 3 else (500, 3000)
    data, drift = run(beta, slices, warmup, measure, seed, cells=cells, q=q, twist=0.1)
    return [(*job, batch, co, counter, drift)
            for batch, (co, counter) in enumerate(data[:, -2:].reshape(-1, 200, 2).mean(axis=1))]


if __name__ == "__main__":
    cases = ((1, 1.3, 3, 26), (2, 1.3, 1, 26), (2, 1.3, 3, 26), (2, 2., 3, 40))
    filename = "afqmc_flux_batches.csv"
    if "--size-check" in sys.argv:
        cases = ((3, 1.3, 3, 26), (2, 1.3, 3, 52))
        filename = "afqmc_flux_checks.csv"
    if "--cold" in sys.argv:
        cases = ((2, 4., 3, 80),)
        filename = "afqmc_flux_cold.csv"
    jobs = [(*case, seed) for case in cases
            for seed in (421, 422, 423, 424)]
    with ProcessPoolExecutor(max_workers=4) as pool, Path(__file__).with_name(
            filename).open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("cells", "beta", "q", "slices", "seed", "batch", "coflow",
                         "counterflow", "max_green_drift"))
        for rows in pool.map(run_chain, jobs):
            writer.writerows(rows)
            out.flush()
            print(rows[0][:5], flush=True)
