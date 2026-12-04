from pathlib import Path

import numpy as np

from afqmc import simulate
from afqmc.lattice import HoneycombLattice
from models.counterflow_quadrupling.model import CounterflowQuadruplingModel
from models.counterflow_quadrupling.observable import counterflow_observables


# Start with a small lattice and a short temperature scan.
# For HoneycombLattice, L counts unit cells: N = 2 * L**2.
L = 2
t = 1.0
U = -6.0
mu = -3.1
d = 1.0
q = 3.0
betas = np.array([0.25, 0.5, 1.0, 1.5])
dtau = 0.05
rebuild_interval = 1
thermalization = 200
measurements = 500
seed = 1234
output = Path("data/counterflow_quadrupling_scan.npz")

lattice = HoneycombLattice(L)
slice_counts = np.maximum(1, np.rint(betas / dtau).astype(int))
seeds = seed + np.arange(len(betas))
results = {}
output.parent.mkdir(parents=True, exist_ok=True)

for index, (beta, M, run_seed) in enumerate(zip(betas, slice_counts, seeds)):
    print(f"beta = {beta:g}, N = {lattice.N}, M = {M}", flush=True)
    model = CounterflowQuadruplingModel(
        lattice, t=t, U=U, mu=mu, d=d, q=q, dtau=beta / M
    )
    samples = simulate(
        model,
        M=M,
        thermalization=thermalization,
        measurements=measurements,
        observable=counterflow_observables,
        seed=run_seed,
        rebuild_interval=rebuild_interval,
    )
    for name, values in samples.items():
        results.setdefault(name, []).append(values)

    print("  density per component:", samples["density"].mean(axis=0))
    print("  double occupancy:", samples["double_occupancy"].mean(axis=0))
    print("  S_pair:", samples["S_pair"].mean(axis=0))
    print(f"  S_counterflow: {samples['S_counterflow'].mean():.6f}")

    # Save completed temperatures so an interrupted scan keeps its results.
    completed = index + 1
    np.savez_compressed(
        output,
        lattice="honeycomb", L=L, N=lattice.N,
        t=t, U=U, mu=mu, d=d, q=q,
        betas=betas[:completed], M=slice_counts[:completed],
        dtau=betas[:completed] / slice_counts[:completed],
        seeds=seeds[:completed],
        thermalization=thermalization, measurements=measurements,
        rebuild_interval=rebuild_interval,
        bonds=np.asarray(lattice.bonds),
        **{name: np.stack(values) for name, values in results.items()},
    )
    print(f"Saved {completed} temperatures to {output}", flush=True)