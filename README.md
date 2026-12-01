# Auxiliary Field Quantum Monte Carlo

From the repository root, install the package in your Python environment with `python -m pip install -e .`. The library lives in `src/afqmc`, with simulation scripts in `runs` and plotting scripts in `analysis`.

The bundled Hubbard run uses an 8 × 8 square, `U=4`, `beta=4`, 40 time slices, and seed 42. Its 10 warmup sweeps and 20 measured sweeps make it a short working example. To plot those measurements, run

```sh
python analysis/hubbard_spin_correlations.py data/hubbard/L8_U4_beta4_seed42
```

Add `--output spin.png` to save the figure. To reproduce the example in a fresh directory, run

```sh
python runs/hubbard_half_filled.py --output-dir data/hubbard/repeat
```

Use `--help` to see the run settings. Each run writes `parameters.json` and `measurements.npz`. The first axis of every saved array is the measured sweep. Each spin-correlation sample is a site-by-site matrix. The same run interface works in Python.

```python
from afqmc.lattice import SquareLattice
from afqmc.models import HubbardModel
from afqmc.runtime import RuntimeGreenFunction, TimeGrid

model = HubbardModel(lattice=SquareLattice(L=4), t=1.0, U=4.0)
grid = TimeGrid(beta=1.0, n_slices=10)
run = RuntimeGreenFunction(model, grid, rng=42)
run.run(thermalization=10, measure=20)
print(run.measurements["double_occupancy"])
```

`SquareLattice` knows the bonds and boundaries. `TimeGrid` works out `dtau = beta / n_slices`. The runtime calls `model.prepare(dtau)` once per run so the same Hamiltonian can be used at several temperatures. Each measured sweep adds one sample to each named observable.

### Adding a model

Use `PreparedHubbard` in `src/afqmc/models/hubbard.py` as a small example. A prepared model supplies its sector labels, a kinetic matrix `kinetic(sector)`, and the interaction diagonal `diagonal(field_slice, sector)`. It creates an array with `initial_field(n_slices, rng)` whose rows are time slices and whose columns are field variables. The Hubbard measurement formulas live in `src/afqmc/observables.py`.

`propose(X, slice_index, field_index, rng)` reads the current field and returns a `LocalProposal`. Give it the new field value and, for each affected sector, one orbital index and the fractional change in its diagonal factor. The optional `correction` multiplies the determinant ratio and can include a field-weight ratio or a reverse/forward proposal probability. The sampler commits the field after acceptance. `measure(X, greens)` returns a dictionary of scalars or arrays at the final slice of a sweep.

This update works when each move changes one diagonal entry per affected sector and the combined weight is real and nonnegative. For the interacting half-filled Hubbard example, use an even periodic square so hopping connects opposite sublattices. The small-lattice checks run with `python -m unittest discover -s tests`.

## Model

In this project we will study the two dimensional repulsive Hubbard model with AFQMC and use it to reproduce the emergent antiferromagnetic correlations observed in ultra cold atom experiments.

The Model Hamiltonian is given by 

$$
H = -t \sum_{\langle ij\rangle, \sigma} (c_{i\sigma}^\dagger c_{j \sigma} + \text{h.c.}) + U \sum_i \left( n_{i\uparrow} - \frac{1}{2} \right) \left( n_{i \downarrow} - \frac{1}{2} \right).
$$

We assume that the lattice system is at half filling $\braket{n_{i \uparrow} + n_{i \downarrow}} = 1$. Working with a 2D square lattice let $N_s = L \times L$.

## Observable

The observable that we are interested are the double occupancy 

$$
D = \frac{1}{N_s} \sum_i \braket{n_{i \uparrow} n_{i \downarrow}} 
$$

and correlated spin.

## Implementation

The sampler updates the Green function after each accepted local move and propagates it to the next time slice. Every five slices it rebuilds the Green function from the field. For longer grids, a pivoted QR factorization keeps the large and small scales of the matrix product separate during the rebuild.

To implement the algorithm, we will use $X$ as our auxiliery field, and $M$ imaginary time slices. Therefore X will have the shape $M \times N_s$.

We are going to calculate the partition function using the determinant identity for quadratic fermions 

$$
Z = C \sum_X W[X], \quad W[X] = \prod_\sigma \det(I + B_M^\sigma B_{M-1}^\sigma \cdots B_1^\sigma)
$$ 

where we have that 

$$
B_l^\sigma = e^{-\Delta \tau k / 2} e^{\sigma \lambda D_l} e^{-\Delta \tau k / 2} = T V_l^\sigma T
$$ 

where $\cosh \lambda = \exp (\Delta \tau U / 2) $ and $\Delta \tau = \beta / M$ is our imaginary time slice. The two matrices $k$ and $D_l$ are the single particle hopping matrix as well as the single particle diagonal matrix at imaginary time slice $l$ that we get after using HS transformation on our repulsive term.
