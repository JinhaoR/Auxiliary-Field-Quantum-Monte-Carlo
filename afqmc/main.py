import numpy as np

from afqmc.lattice import SquareLattice
from models.hubbard_model.model import HubbardModel
from models.hubbard_model.observable import hubbard_observables
from afqmc.runtime import RuntimeGreenFunction

L = 8
beta = 4.0
M = 40

lattice = SquareLattice(L)
model = HubbardModel(lattice, t=1.0, U=4.0, dtau=beta / M)

# Checkerboard signs for the square-lattice AF structure factor.
sites = np.arange(lattice.N)
eta = (-1) ** (sites % L + sites // L)

def observe(G):
    return hubbard_observables(G, eta)

run = RuntimeGreenFunction(model, M)
run.run(thermalization=1000, measure=1000, observable=observe)
print("Density:", np.mean(run.measurements["density"]))
print("Double occupancy:", np.mean(run.measurements["double_occupancy"]))
print("S_AF:", np.mean(run.measurements["S_AF"]))

mean_spin_correlation = np.mean(run.measurements["spin_correlation"], axis=0)
