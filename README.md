# Auxiliary Field Quantum Monte Carlo

## How to approach a new model

1. **Write the Hamiltonian as $\hat H=\hat K+\hat V$.** Put the terms that are quadratic in the fermion operators in $\hat K$. For example, single-particle hopping and chemical potential both belong here. The interaction terms go in $\hat V$.

2. **Choose a single-particle basis.** Give each state a label, such as site, spin, and orbital. If the Hamiltonian and the auxiliary-field transformation preserve separate sectors, we can work with a smaller matrix for each sector. For the Hubbard model, we use the lattice sites as our basis and keep one matrix per spin.

3. **Choose the time step.** For inverse temperature $\beta$ and $M$ imaginary-time slices, set $\Delta\tau=\beta/M$. Use the symmetric Trotter split on each slice:

   $$
   e^{-\Delta\tau\hat H}
   \approx
   e^{-\Delta\tau\hat K/2}
   e^{-\Delta\tau\hat V}
   e^{-\Delta\tau\hat K/2}.
   $$

4. **Build the single-particle matrix $k$ of $\hat K$.** The lattice gives us the sites and bonds. The model assigns a matrix element to each one. For example, a nearest-neighbor bond $(i,j)$ with real hopping $-t$ gives $k_{ij}=k_{ji}=-t$. Compute the kinetic half-step $T=e^{-\Delta\tau k/2}$ once.

5. **Choose an auxiliary-field transformation for $\hat V$.** For a fixed field configuration $x_\ell$ on slice $\ell$, write down the one-body matrix $V_\ell(x_\ell)$ acting on the fermions. For the Hubbard model, each site contributes one diagonal factor. A model with bond fields can also have off-diagonal factors. If a slice contains several factors, specify the order in which they act. Keep track of any scalar weight carried by the fields.

6. **Build the slice propagator and multiply in time order.** For each sector $s$, the symmetric slice is $B_{\ell,s}=T V_{\ell,s}T$. For the full field configuration $X$, form

   $$
   P_s[X]=B_{M,s}\cdots B_{1,s}.
   $$

   During a sweep the code uses $F=T^2$ and crosses the kinetic step first, followed by the fields in that slice. This gives the equivalent slice $A_{\ell,s}=V_{\ell,s}F$. Before measuring, the runtime converts the Green matrix back to the symmetric convention with $G_s^{\mathrm{measure}}=T G_s^{\mathrm{sweep}}T^{-1}$.

7. **Use the Green function for both updates and measurements.** The configuration weight and equal-time Green function are

   $$
   W[X]=w_{\mathrm{field}}[X]\prod_s\det(I+P_s[X]),
   \qquad
   G_s[X]=(I+P_s[X])^{-1}.
   $$

   First establish that your field transformation gives real, nonnegative total weights in the regime you want to simulate. During a sweep, we propagate $G$ to the field we want to change and use it to calculate the determinant ratio for each affected sector. We multiply those ratios by the scalar field-weight ratio and make one acceptance decision. If the move is accepted, we update $X$ and apply a rank-one update to $G$. After thermalization, we take one measurement per sweep.

## What the model file provides

The model defines how a field acts on the fermions. `MonteCarloGreen` handles propagation, acceptance, and the Green-function update. The current engine uses the same kinetic matrix `T` for every sector and supports one changed matrix entry per local factor in each affected sector.

| In `model.py` | What it provides |
|---|---|
| `model.T` | The single-particle kinetic half-step from step 4. |
| `model.sectors` | The labels of the independent blocks. The Hubbard model uses `(+1, -1)` for spin up and spin down. |
| `model.initial_field(M, rng)` | The starting array `X`, with one row per time slice and one column per field. For Hubbard there is one field per site. The column order sets the order in which the sampler visits the factors. |
| `model.factor(k, x, sector)` | The local factor for field number `k` at its current value `x`. Return `(a, b, v)` to start from the identity and add `v` at row `a`, column `b`. Return `None` if the factor is the identity in this sector. |
| `model.propose(k, x, rng)` | Return `new_x, changes, field_ratio`. `changes` maps each affected sector to `(a, b, delta)`. `field_ratio` is the new scalar field weight divided by the old one. For an asymmetric proposal, also include the reverse-to-forward proposal probability ratio here. |

The distinction between `factor()` and `propose()` is easiest to see for one Hubbard field. Suppose the field at site `i` has value $x$ and electron spin $\sigma$ sees a diagonal factor $e^{\sigma\lambda x}$.

- `factor()` describes what is there **now**. It returns `(i, i, v)` with $v=e^{\sigma\lambda x}-1$, since the identity already contributes one on the diagonal.
- `propose()` describes **what changes** under $x\to-x$. The new factor divided by the old one is $e^{-2\sigma\lambda x}$, so it returns `delta` $=e^{-2\sigma\lambda x}-1$ for that spin. The bare weights of the two Hubbard field values are equal, so `field_ratio = 1.0`.

For a bond, `a` and `b` can be different. The same convention applies: `(a, b, delta)` describes the single entry added to the identity in $D_{\mathrm{new}}D_{\mathrm{old}}^{-1}$.

## What the observable file provides

The runtime calls `observable(G)` after each measured sweep. `G` is a dictionary of equal-time Green matrices indexed by sector. The function returns a dictionary with one entry per observable. For example, average density per site in the spinful Hubbard model can be measured with:

```python
def observe(G):
    n_up = 1 - G[+1].diagonal()
    n_down = 1 - G[-1].diagonal()
    return {"density": (n_up + n_down).mean()}
```

Each call adds one sample to `run.measurements["density"]`. An observable can also return an array, such as a site-by-site spin correlation matrix. If it needs extra information, such as the checkerboard signs for the antiferromagnetic structure factor, set that up once in `runs/hubbard.py` and pass it through the measurement function.

## How the files fit together

```mermaid
flowchart TD
    Main["runs/hubbard.py"] -->|chooses lattice and parameters| Model["model.py"]
    Main -->|starts run| Runtime["runtime.py"]
    Runtime -->|requests initial field| Model
    Runtime -->|runs sweeps| MC["monte_carlo.py"]
    MC -->|asks for factors and proposed changes| Model
    MC -->|sector Green matrices| Runtime
    Runtime -->|calls observable with G| Obs["observable.py"]
    Obs -->|named measurements| Runtime
```

The [Hubbard model](models/hubbard_model/model.py), its [observables](models/hubbard_model/observable.py), and the [run script](runs/hubbard.py) give a complete example. From the repository root, run `python -m runs.hubbard`. The script saves the measurement arrays in `data/hubbard.npz`, readable with `numpy.load`.

The current sampler rebuilds $G$ from the full matrix product after each sweep. At larger $\beta$, that product can lose numerical precision. Stabilizing the rebuild is still open.