from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


source = Path("data/counterflow_quadrupling_scan.npz")
figure = source.with_suffix(".png")
block_size = 50


def mean_and_error(values):
    """Use contiguous blocks to estimate the error of the sample mean."""
    n_beta, n_samples = values.shape[:2]
    n_blocks = n_samples // block_size
    if n_blocks < 2:
        raise ValueError("Need at least two blocks; increase measurements or reduce block_size.")

    blocks = values[:, :n_blocks * block_size].reshape(
        n_beta, n_blocks, block_size, *values.shape[2:]
    )
    block_means = blocks.mean(axis=2)
    error = block_means.std(axis=1, ddof=1) / np.sqrt(n_blocks)
    return values.mean(axis=1), error


with np.load(source) as data:
    beta_t = data["betas"] * float(data["t"])
    density = data["density"]
    double_occupancy = data["double_occupancy"]
    S_pair = data["S_pair"]
    S_counterflow = data["S_counterflow"]
    lattice_name = str(data["lattice"])
    N = int(data["N"])
    U, mu, d, q = (float(data[key]) for key in ("U", "mu", "d", "q"))

fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)

component_panels = [
    (axes[0, 0], density, "Density", r"$n_\alpha$"),
    (axes[0, 1], double_occupancy, "Double occupancy", r"$D_\alpha$"),
    (axes[1, 0], S_pair, "Pair structure factor", r"$S_{\mathrm{pair},\alpha}$"),
]
for ax, values, title, ylabel in component_panels:
    mean, error = mean_and_error(values)
    for component in range(2):
        ax.errorbar(
            beta_t, mean[:, component], yerr=error[:, component],
            fmt="o-", capsize=3, label=f"Component {component + 1}",
        )
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()

mean, error = mean_and_error(S_counterflow)
axes[1, 1].errorbar(beta_t, mean, yerr=error, fmt="o-", capsize=3)
axes[1, 1].set_title("Counterflow structure factor")
axes[1, 1].set_ylabel(r"$S_{\mathrm{counterflow}}$")

for ax in axes.flat:
    ax.set_xlabel(r"$\beta t$")
    ax.grid(alpha=0.3)

fig.suptitle(
    f"Counterflow model: {lattice_name}, N={N}\n"
    f"U={U:g}, mu={mu:g}, d={d:g}, q={q:g}"
)
fig.savefig(figure, dpi=200)
print(f"Saved {figure}")
plt.show()