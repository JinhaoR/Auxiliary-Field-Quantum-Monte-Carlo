# Auxiliary Field Quantum Monte Carlo

This code uses AFQMC to sample auxiliary-field configurations and measure observables. For each configuration, the fermions contribute a determinant weight. The model provides the matrices and possible field changes, while `simulate()` runs the sampling.

The sampler supports real-valued models: the kinetic half-step `T`, local factor coefficients `v`, proposal changes `delta`, and scalar field ratios must be real. Individual sector determinants may have either sign. The total configuration weight and combined Metropolis ratio must be nonnegative. Models with complex propagators are outside the supported scope, even when conjugate sectors give a real total weight.

## Running a simulation

Choose the physical parameters, simulation parameters, and observables in a Python run script. The [Hubbard run script](runs/hubbard.py) gives a complete example. From the repository root, run:

```bash
python -m runs.hubbard
```

Once the model and observable function are defined, the simulation is called with:

```python
from afqmc import simulate

samples = simulate(
    model,
    M=40,
    rebuild_interval=5,
    thermalization=1000,
    measurements=1000,
    observable=observe,
    seed=1234,
)

print(samples["density"].mean())
```

`M` is the number of imaginary-time slices. When building the model, set $\Delta\tau=\beta/M$ for the inverse temperature $\beta$ you want.

After thermalization, the simulation takes one measurement per sweep. It returns a dictionary of NumPy arrays. A scalar observable has shape `(measurements,)`; an $N\times N$ matrix observable has shape `(measurements, N, N)`.

The Hubbard run script saves these arrays in `data/hubbard.npz`, which can be read with `numpy.load`.

## Adding a model

Choose a single-particle basis and an auxiliary-field transformation for the interaction. Then inherit from [`Model`](afqmc/model.py):

```python
from afqmc.model import Model
```

The model provides:

| Member | What it provides |
|---|---|
| `T` | The kinetic half-step $T=e^{-\Delta\tau k/2}$, where $k$ is the single-particle matrix of the quadratic part of the Hamiltonian. The same `T` is used for every sector. |
| `sectors` | Labels for the independent fermion blocks. Each sector contributes one determinant. |
| `initial_field(M, rng)` | A NumPy array `X` with shape `(M, number_of_fields)`. |
| `factor(field, x, sector)` | The local matrix for a field at its current value. |
| `propose(field, x, rng)` | A proposed field value and its effect on the matrices and scalar weight. |

The supplied `rng` is the random-number generator for the run.

### Local factors

`factor()` returns `(a, b, v)` for

$$
D=I+vE_{ab},
$$

where $E_{ab}$ has a single one at row $a$, column $b$. Return `None` if the factor is the identity. The factors act in the column order of `X`, starting with column zero.

### Proposed changes

`propose()` returns `new_x, changes, field_ratio`. For each affected sector, `changes[sector] = (a, b, delta)` describes

$$
D_{\mathrm{new}}D_{\mathrm{old}}^{-1}
=
I+\delta E_{ab}.
$$

`field_ratio` is the new scalar field weight divided by the old one. For an asymmetric proposal, also include the reverse-to-forward proposal-probability ratio. The simulation calculates the fermion determinant contribution.

See the [Hubbard model](models/hubbard_model/README.md) for a complete example.

## Defining observables

The function `observe(G)` receives a dictionary of Green matrices indexed by sector, with the convention

$$
G_{s,ij}=\langle c_{is}c^\dagger_{js}\rangle_X.
$$

For Hubbard, the density can be measured with:

```python
def observe(G):
    n_up = 1 - G[+1].diagonal()
    n_down = 1 - G[-1].diagonal()

    return {"density": (n_up + n_down).mean()}
```

Return a dictionary of named scalar or array-valued estimators. Their samples become the entries returned by `simulate()`. With the current implementation, return a fresh array on each call for array-valued observables.

The sampler rebuilds the Green matrices with pivoted QR every five time slices and at the end of each sweep. To shorten that interval, pass, for example, `rebuild_interval=3` to `simulate()`. A negative or nonfinite combined ratio, a failed factorization, or excessive drift between propagated and rebuilt matrices stops the run. The [stabilization report](REPORT.md) gives the checks, timings, and tested parameter ranges.
