"""Plot and summarize the saved zero-twist QMC runs."""

import csv
from itertools import groupby
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).parent


def estimate(bins):
    """Pool equal-length chains and retain covariance between the two channels."""
    def observables(values):
        co, counter = values.T
        return np.stack((co, counter, (co - counter) / (co + counter)), axis=-1)

    def jackknife(rows):
        deleted = (rows.sum(axis=0) - rows) / (len(rows) - 1)
        return np.sqrt(len(rows) - 1) * observables(deleted).std(axis=0)

    chains = bins.mean(axis=1)
    all_bins = bins.reshape(-1, 2)
    return observables(chains.mean(axis=0)), np.maximum(jackknife(chains), jackknife(all_bins))


def read_results(name):
    with (ROOT / name).open() as stream:
        rows = list(csv.DictReader(stream))
    for key, group in groupby(rows, lambda r: (int(r["cells"]), float(r["beta"]),
                                               int(r["q"]), int(r.get("slices", 0)))):
        bins = [[[float(r["coflow"]), float(r["counterflow"])] for r in chain]
                for _, chain in groupby(group, lambda r: r["seed"])]
        yield key, estimate(np.array(bins))


if __name__ == "__main__":
    afqmc = dict(read_results("afqmc_flux_batches.csv"))
    afqmc.update(read_results("afqmc_flux_checks.csv"))
    afqmc.update(read_results("afqmc_flux_cold.csv"))
    for label, results in (("AFQMC", afqmc), ("CT-INT", dict(read_results("ctint_batches.csv")))):
        for key, (mean, err) in results.items():
            print(label, key, "mean", mean.round(4), "SE", err.round(4))

    cases = [(2, 1.3, 1, 26), (2, 1.3, 3, 26), (3, 1.3, 3, 26)]
    fig, ax = plt.subplots(figsize=(6, 3.45), layout="constrained")
    for col, label, offset, color in [(0, "Coflow", -0.07, "#21718a"),
                                      (1, "Counterflow", 0.07, "#a24928")]:
        means, errors = zip(*(afqmc[key] for key in cases))
        ax.errorbar(np.arange(3) + offset, np.array(means)[:, col],
                    yerr=np.array(errors)[:, col], fmt="o", capsize=4, color=color, label=label)
    ax.set_xticks(range(3), ["8 sites, q=1", "8 sites, q=3", "18 sites, q=3"])
    ax.set(ylabel="Pair-twist response (hopping units)", ylim=(0, None), xlim=(-0.4, 2.4),
           title="Fermionic AFQMC at β = 1.3")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(ROOT / "counterflow.png", dpi=180)
