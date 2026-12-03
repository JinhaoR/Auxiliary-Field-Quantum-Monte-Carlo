# Repulsive Hubbard model

## Model

In this project we study the two-dimensional repulsive Hubbard model with AFQMC. Our aim is to reproduce the antiferromagnetic correlations observed in ultracold-atom experiments.

The Hamiltonian is

$$
\hat H
=
-t\sum_{\langle ij\rangle,\sigma}
\left(
c_{i\sigma}^\dagger c_{j\sigma}
+\mathrm{h.c.}
\right)
+
U\sum_i
\left(n_{i\uparrow}-\frac12\right)
\left(n_{i\downarrow}-\frac12\right),
$$

where $t$ is the hopping amplitude and $U>0$ is the repulsive interaction.

We use a square lattice with periodic boundaries and $N_s=L^2$ sites. We take $L$ to be even so that the periodic lattice is bipartite. The shifted interaction lets us work at half filling with no additional chemical-potential term:

$$
\langle n_{i\uparrow}+n_{i\downarrow}\rangle=1.
$$

## Observables

We measure the density and double occupancy,

$$
n=\frac{1}{N_s}\sum_i
\langle n_{i\uparrow}+n_{i\downarrow}\rangle,
\qquad
D=\frac{1}{N_s}\sum_i
\langle n_{i\uparrow}n_{i\downarrow}\rangle.
$$

The density is one at half filling. The double occupancy tells us how often both spins occupy the same site.

For the spin correlations, we define

$$
S_i^z=\frac12(n_{i\uparrow}-n_{i\downarrow}),
\qquad
C_{ij}=\langle S_i^zS_j^z\rangle.
$$

We also measure the antiferromagnetic structure factor,

$$
S_{\mathrm{AF}}
=
\frac{1}{N_s}\sum_{ij}\eta_i\eta_j C_{ij},
\qquad
\eta_i=(-1)^{x_i+y_i}.
$$

The alternating signs make correlations with the antiferromagnetic pattern add together. Here the structure factor uses the $z$ component of the spin.

## Auxiliary fields

We divide the inverse temperature $\beta$ into $M$ slices, with $\Delta\tau=\beta/M$. There is one Ising auxiliary field $x_{\ell,i}\in\{-1,+1\}$ for each site and time slice, so `X` has shape `(M, N_s)`.

For each site, the discrete Hubbard–Stratonovich transformation is

$$
e^{-\Delta\tau U(n_\uparrow-\frac12)(n_\downarrow-\frac12)}
=
\frac{e^{-\Delta\tau U/4}}{2}
\sum_{x=\pm1}
e^{\lambda x(n_\uparrow-n_\downarrow)},
$$

where

$$
\cosh\lambda=e^{\Delta\tau U/2}.
$$

For a fixed field, the interaction is now expressed through terms that are quadratic in the fermion operators.

## Single-particle matrices

We use the lattice sites as our basis and keep one matrix for each spin. We label spin up by $\sigma=+1$ and spin down by $\sigma=-1$.

The hopping matrix has $k_{ij}=-t$ for nearest neighbours and zero otherwise. The kinetic half-step is

$$
T=e^{-\Delta\tau k/2}.
$$

On time slice $\ell$, define

$$
D_\ell=\operatorname{diag}(x_{\ell,1},\ldots,x_{\ell,N_s}),
\qquad
V_{\ell,\sigma}=e^{\sigma\lambda D_\ell}.
$$

The symmetric Trotter slice is then

$$
B_{\ell,\sigma}=T V_{\ell,\sigma}T.
$$

Using the determinant identity for quadratic fermions, the partition function is approximated by

$$
Z\approx C\sum_X W[X],
\qquad
W[X]
=
\prod_{\sigma=\pm1}
\det\!\left(
I+B_{M,\sigma}\cdots B_{1,\sigma}
\right).
$$

The constant $C$ collects the HS prefactors and does not depend on $X$. At half filling on this bipartite lattice, particle-hole symmetry makes the total weight nonnegative.

## What the model provides

The [model class](model.py) provides `T`, the sectors `(+1, -1)`, and the methods required by `Model`.

`initial_field(M, rng)` creates the initial Ising fields. For a field at site $i$, `factor(i, x, sigma)` returns

$$
(i,i,v_\sigma),
\qquad
v_\sigma=e^{\sigma\lambda x}-1.
$$

For a proposed flip $x\to-x$, `propose(i, x, rng)` returns the new field value and a change for each spin:

$$
\mathrm{changes}[\sigma]=(i,i,\delta_\sigma),
\qquad
\delta_\sigma=e^{-2\sigma\lambda x}-1.
$$

The two field values have equal scalar weights, and the flip proposal is symmetric, so `field_ratio = 1.0`.

## Measurements in the code

The [observable function](observable.py) uses the Green matrices supplied by the simulation. The local density estimator is

$$
n_{i\sigma}[X]=1-G_{\sigma,ii}[X].
$$

For each configuration, the two spin sectors are independent. The double-occupancy estimator is therefore the site average of $n_{i\uparrow}[X]n_{i\downarrow}[X]$. We then average these estimates over the sampled configurations.

The function returns `density`, `double_occupancy`, `spin_correlation`, and `S_AF`. The simulation collects one sample of each after every measured sweep.

See [`runs/hubbard.py`](../../runs/hubbard.py) for the run parameters and output.