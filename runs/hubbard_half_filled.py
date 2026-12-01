"""Run the half-filled Hubbard model and save one sample per measured sweep."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from afqmc.lattice import SquareLattice
from afqmc.models import HubbardModel
from afqmc.runtime import RuntimeGreenFunction, TimeGrid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--L", type=int, default=8)
    parser.add_argument("--U", type=float, default=4.0)
    parser.add_argument("--t", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=4.0)
    parser.add_argument("--n-slices", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--thermalization", type=int, default=10)
    parser.add_argument("--measure", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, help="New directory for this run")
    args = parser.parse_args()
    if args.thermalization < 0 or args.measure < 1:
        parser.error("Use at least one measured sweep and a nonnegative warmup")
    name = f"L{args.L}_U{args.U:g}_beta{args.beta:g}_seed{args.seed}"
    output = args.output_dir or Path("data", "hubbard", name)
    if output.exists():
        parser.error(f"{output} already exists. Choose a new --output-dir for this run.")

    grid = TimeGrid(beta=args.beta, n_slices=args.n_slices)
    model = HubbardModel(lattice=SquareLattice(args.L), t=args.t, U=args.U)
    run = RuntimeGreenFunction(model, grid, rng=args.seed)
    run.run(thermalization=args.thermalization, measure=args.measure)

    parameters = {k: v for k, v in vars(args).items() if k != "output_dir"}
    parameters.update(model="half_filled_hubbard", dtau=grid.dtau)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish both files together, with the same permissions as other run data.
    staged = output.with_name(f".{output.name}-{uuid4().hex}")
    staged.mkdir()
    try:
        metadata = json.dumps(parameters, indent=2) + "\n"
        (staged / "parameters.json").write_text(metadata, encoding="utf-8")
        np.savez_compressed(staged / "measurements.npz", **run.measurements)
        staged.rename(output)
    except BaseException:
        (staged / "parameters.json").unlink(missing_ok=True)
        (staged / "measurements.npz").unlink(missing_ok=True)
        staged.rmdir()
        raise
    print(f"Saved {args.measure} measured sweeps to {output}")


if __name__ == "__main__":
    main()
