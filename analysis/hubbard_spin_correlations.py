"""Plot the average spin correlation by displacement from a saved Hubbard run."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from afqmc.lattice import SquareLattice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, help="Save the plot to this file")
    args = parser.parse_args()
    parameters = json.loads((args.run_dir / "parameters.json").read_text(encoding="utf-8"))
    lattice = SquareLattice(parameters["L"])
    with np.load(args.run_dir / "measurements.npz", allow_pickle=False) as data:
        correlations = data["spin_correlation"].mean(axis=0)
        print("Mean density:", data["density"].mean())
        print("Mean double occupancy:", data["double_occupancy"].mean())
        print("Mean antiferromagnetic structure factor:", data["spin_structure_factor"].mean())

    spatial = lattice.spatial_correlations(correlations)
    figure, ax = plt.subplots()
    limit = np.abs(spatial).max()
    image = ax.imshow(spatial, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
    figure.colorbar(image, ax=ax, label=r"$C^{zz}(\Delta x,\Delta y)$")
    ax.set(xlabel=r"$\Delta x$", ylabel=r"$\Delta y$")
    if args.output:
        figure.savefig(args.output, bbox_inches="tight")
    else:
        plt.show()
    plt.close(figure)


if __name__ == "__main__":
    main()
