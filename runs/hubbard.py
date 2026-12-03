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
beta = 4.0

# Simulation parameters
M = 40
rebuild_interval = 5  # Time slices between Green matrix rebuilds
thermalization = 1000
measurements = 1000
seed = 1234
output = Path("data/hubbard.npz")


lattice = SquareLattice(L)
model = HubbardModel(
    lattice,
    t=t,
    U=U,
    dtau=beta / M,
)

# Checkerboard signs for the AF structure factor.
sites = np.arange(lattice.N)
eta = (-1) ** (sites % L + sites // L)


def observe(G):
    return hubbard_observables(G, eta)


samples = simulate(
    model,
    M=M,
    rebuild_interval=rebuild_interval,
    thermalization=thermalization,
    measurements=measurements,
    observable=observe,
    seed=seed,
)
output.parent.mkdir(parents=True, exist_ok=True)
np.savez(output, **samples)
print("Density:", samples["density"].mean())
print("Double occupancy:", samples["double_occupancy"].mean())
print("S_AF:", samples["S_AF"].mean())
