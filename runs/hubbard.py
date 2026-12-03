from pathlib import Path

import numpy as np

from afqmc import simulate
from afqmc.lattice import SquareLattice
from models.hubbard_model.model import HubbardModel
from models.hubbard_model.observable import hubbard_observables


# Physical parameters
L = 8
t = 1.0
U = 4.0
betas = np.array([0.5, 1.0, 2.0, 4.0])

# Simulation parameters
dtau = 0.1
rebuild_interval = 5
thermalization = 1000
measurements = 1000
seed = 1234

output = Path("data/hubbard_scan.npz")


lattice = SquareLattice(L)

# Checkerboard signs for the AF structure factor.
sites = np.arange(lattice.N)
eta = (-1) ** (sites % L + sites // L)


def observe(G):
    return hubbard_observables(G, eta)


slice_counts = np.rint(betas / dtau).astype(int)
seeds = seed + np.arange(len(betas))
results = {}

for beta, M, run_seed in zip(betas, slice_counts, seeds):
    print(f"Running beta = {beta:g}, M = {M}", flush=True)

    model = HubbardModel(
        lattice,
        t=t,
        U=U,
        dtau=beta / M,
    )

    samples = simulate(
        model,
        M=M,
        rebuild_interval=rebuild_interval,
        thermalization=thermalization,
        measurements=measurements,
        observable=observe,
        seed=run_seed,
    )

    for name, values in samples.items():
        results.setdefault(name, []).append(values)

    print(
        f"  density = {samples['density'].mean():.6f}, "
        f"D = {samples['double_occupancy'].mean():.6f}, "
        f"S_AF = {samples['S_AF'].mean():.6f}"
    )

output.parent.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    output,
    L=L,
    t=t,
    U=U,
    betas=betas,
    M=slice_counts,
    dtau=betas / slice_counts,
    seeds=seeds,
    thermalization=thermalization,
    measurements=measurements,
    rebuild_interval=rebuild_interval,
    bonds=np.asarray(lattice.bonds),
    **{name: np.stack(values) for name, values in results.items()},
)

print(f"Saved measurements to {output}")