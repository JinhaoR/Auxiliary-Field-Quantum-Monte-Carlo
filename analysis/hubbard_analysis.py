from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


input_file = Path("data/hubbard_scan.npz")
figure_file = input_file.with_suffix(".png")
block_size = 50


def mean_and_error(values):
    """Rows are beta values; columns are successive measurements."""
    n_beta, n_samples = values.shape
    n_blocks = n_samples // block_size

    if n_blocks < 2:
        raise ValueError(
            "Need at least two blocks. "
            "Collect more measurements or reduce block_size."
        )

    # Use complete blocks to estimate the sampling error.
    blocks = values[:, :n_blocks * block_size].reshape(
        n_beta, n_blocks, block_size
    )
    block_means = blocks.mean(axis=2)

    mean = values.mean(axis=1)
    error = block_means.std(axis=1, ddof=1) / np.sqrt(n_blocks)

    return mean, error


with np.load(input_file) as data:
    betas = data["betas"]
    L = int(data["L"])
    t = float(data["t"])
    U = float(data["U"])

    # Average over nearest-neighbor bonds separately for each sweep.
    i, j = data["bonds"].T
    nearest_neighbor = data["spin_correlation"][:, :, i, j].mean(axis=-1)

    observables = [
        (data["density"], "Density", r"$n$"),
        (data["double_occupancy"], "Double occupancy", r"$D$"),
        (
            nearest_neighbor,
            "Nearest-neighbor spin correlation",
            r"$\langle S_i^z S_j^z\rangle_{\mathrm{nn}}$",
        ),
        (data["S_AF"], "AF structure factor", r"$S_{\mathrm{AF}}$"),
    ]


fig, axes = plt.subplots(
    2, 2,
    figsize=(10, 7),
    constrained_layout=True,
)

for ax, (values, title, ylabel) in zip(axes.flat, observables):
    mean, error = mean_and_error(values)

    ax.errorbar(
        betas * t,
        mean,
        yerr=error,
        fmt="o-",
        capsize=3,
    )
    ax.set_title(title)
    ax.set_xlabel(r"$\beta t$")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)

# Give density a sensible scale around half filling.
axes[0, 0].axhline(1.0, color="grey", linestyle="--", linewidth=1)
axes[0, 0].set_ylim(0.95, 1.05)

fig.suptitle(rf"Hubbard model: $L={L}$, $U/t={U / t:g}$")
fig.savefig(figure_file, dpi=200)

print(f"Saved figure to {figure_file}")
plt.show()