# Counterflow quadrupling model

This README derives the auxiliary fields and single-particle matrices for the counterflow quadrupling model, then connects them to the two model methods used by our AFQMC sampler:

```python
factor(field, x, sector)
propose(field, x, rng)
```

We keep the calculation in the full fermionic Hilbert space. The on-site and directed-bond auxiliary-field identities are exact. The finite imaginary-time step introduces a separate, controlled Trotter error.

The interface and multiplication conventions below were checked against [`main` at `acd9f5b`](https://github.com/JinhaoR/Auxiliary-Field-Quantum-Monte-Carlo/tree/acd9f5bef39a1faca546a1ff65e8ba76224308e9). In particular, see the [base model](https://github.com/JinhaoR/Auxiliary-Field-Quantum-Monte-Carlo/blob/acd9f5bef39a1faca546a1ff65e8ba76224308e9/afqmc/model.py) and [Monte Carlo sampler](https://github.com/JinhaoR/Auxiliary-Field-Quantum-Monte-Carlo/blob/acd9f5bef39a1faca546a1ff65e8ba76224308e9/afqmc/monte_carlo.py). This document specifies a model implementation; it does not report a completed simulation of this model.

## Contents

1. [Hamiltonian and conventions](#1-hamiltonian-and-conventions)
2. [Basis and kinetic matrix](#2-basis-and-kinetic-matrix)
3. [Trotter decomposition](#3-trotter-decomposition)
4. [On-site auxiliary field](#4-on-site-auxiliary-field)
5. [Directed-bond auxiliary field](#5-directed-bond-auxiliary-field)
6. [Field storage and factor order](#6-field-storage-and-factor-order)
7. [Slice matrices and partition function](#7-slice-matrices-and-partition-function)
8. [The two model methods](#8-the-two-model-methods)
9. [Minimal code for the two methods](#9-minimal-code-for-the-two-methods)
10. [Green updates and propagation](#10-green-updates-and-propagation)
11. [Small checks before production runs](#11-small-checks-before-production-runs)
12. [References](#12-references)

## 1. Hamiltonian and conventions

There are $N$ lattice sites, two components $\alpha=1,2$, and two physical spins $\sigma=\uparrow,\downarrow$. Define

$$
\hat n_{i\alpha\sigma}=c^\dagger_{i\alpha\sigma}c_{i\alpha\sigma},
\qquad
\hat p^\dagger_{i\alpha}=c^\dagger_{i\alpha\uparrow}c^\dagger_{i\alpha\downarrow},
\qquad
\hat p_{i\alpha}=c_{i\alpha\downarrow}c_{i\alpha\uparrow}.
$$

The Hamiltonian is

$$
\hat H=\hat K+\hat H_U+\hat H_d+\hat H_q,
$$

$$
\hat K=-t\sum_{\langle ij\rangle,\alpha,\sigma}
\left(c^\dagger_{i\alpha\sigma}c_{j\alpha\sigma}+\mathrm{h.c.}\right)
-\mu\sum_{i,\alpha,\sigma}\hat n_{i\alpha\sigma},
$$

$$
\hat H_U=U\sum_{i,\alpha}\hat n_{i\alpha\uparrow}\hat n_{i\alpha\downarrow},
$$

$$
\hat H_d=-d\sum_{\langle ij\rangle,\alpha}
\left(\hat p^\dagger_{i\alpha}\hat p_{j\alpha}+\mathrm{h.c.}\right),
$$

$$
\hat H_q=-q\sum_{\langle ij\rangle}
\left(\hat p^\dagger_{i1}\hat p_{j1}
\hat p^\dagger_{j2}\hat p_{i2}+\mathrm{h.c.}\right).
$$

Each undirected bond is counted once; the Hermitian conjugates supply the reverse processes. The parameter point discussed in [Golic, Babaev and Carlström, Eqs. (1)–(2)](https://arxiv.org/html/2605.00137v1) is

$$
t=1,\qquad U=-6,\qquad \mu=-3.1,\qquad d=1,\qquad q=3.
$$

We use the **unshifted** interaction $U n_\uparrow n_\downarrow$, so $U<0$ is attractive. The construction below assumes $U<0$, $d>0$, $q\geq0$, real hopping, and the same kinetic parameters for both spins.

The two transformations are:

| Interaction | Local auxiliary field | Values |
|---|---|---|
| On-site $U$ | $s$ | $-1,+1$ |
| Directed pair hopping $d$ and counterflow $q$, treated together | $\eta=(\eta_1,\eta_2)$ | $(0,0),(1,1),(1,-1),(-1,1),(-1,-1)$ |

The auxiliary signs are classical summation variables. They are distinct from the physical electron spin.

## 2. Basis and kinetic matrix

For a fixed component and spin, use the site basis $|1\rangle,\ldots,|N\rangle$. A one-body operator

$$
\hat A=\sum_{ij}c_i^\dagger A_{ij}c_j
$$

has the $N\times N$ single-particle matrix $A$. Its propagator $e^{\hat A}$ is represented by $e^A$. The row is the destination and the column is the source.

Let $E_{ij}$ have one nonzero entry, equal to one, at row $i$, column $j$. For example, $c_i^\dagger c_j$ is represented by $E_{ij}$.

The kinetic matrix is

$$
k_{ij}=\begin{cases}
-\mu,&i=j,\\
-t,&i,j\text{ are nearest neighbors},\\
0,&\text{otherwise}.
\end{cases}
$$

For $M$ slices and inverse temperature $\beta$, define

$$
\Delta\tau=\beta/M,\qquad T=e^{-\Delta\tau k/2}.
$$

The same real $T$ is used in all four sectors. With the unshifted HS identity below, keep $\mu=-3.1$ in $k$. Do not also replace it by the shifted-interaction chemical potential.

## 3. Trotter decomposition

### 3.1 Time slicing and local terms

Time slicing itself is exact:

$$
Z=\operatorname{Tr}\left[\left(e^{-\Delta\tau\hat H}\right)^M\right].
$$

We use symmetric Trotter splitting to separate the kinetic and interaction parts. We also split the interaction into local factors, because the factors must match the local HS identities.

For one physical bond $\{i,j\}$, define

$$
\hat D_1=\hat p^\dagger_{i1}\hat p_{j1},\qquad
\hat D_2=\hat p^\dagger_{j2}\hat p_{i2},
$$

$$
\hat h_{ij,+}=-d(\hat D_1+\hat D_2)-q\hat D_1\hat D_2,
\qquad
\hat h_{ij,-}=\hat h_{ij,+}^\dagger.
$$

Their sum is the original bond interaction. The direction follows the motion in component 1; component 2 moves oppositely. The physical lattice still has both directions.

Choose a fixed list $\hat h_1,\ldots,\hat h_J$ containing:

- All $2N$ on-site terms $U n_{i\alpha\uparrow}n_{i\alpha\downarrow}$.
- Both directed terms for every undirected bond: $2N_b$ terms.

Thus $J=2N+2N_b$ and $\hat H_{\mathrm{int}}=\sum_{r=1}^J\hat h_r$.

### 3.2 Use one explicit symmetric ordering

Throughout this README, every occurrence of a local interaction factor has duration

$$
\delta_\tau=\Delta\tau/2.
$$

The interaction product is

$$
\hat{\mathcal V}_{\Delta\tau}=
e^{-\delta_\tau\hat h_1}\cdots e^{-\delta_\tau\hat h_J}
e^{-\delta_\tau\hat h_J}\cdots e^{-\delta_\tau\hat h_1}.
$$

The complete slice is

$$
\hat S_{\Delta\tau}=
e^{-\Delta\tau\hat K/2}\,
\hat{\mathcal V}_{\Delta\tau}\,
e^{-\Delta\tau\hat K/2}.
$$

Recursive application of the two-term Strang formula gives

$$
e^{-\Delta\tau\hat H}=\hat S_{\Delta\tau}+O(\Delta\tau^3).
$$

At fixed $\beta$, the accumulated error is $O(\Delta\tau^2)$. Define $Z_{\Delta\tau}=\operatorname{Tr}[(\hat S_{\Delta\tau})^M]$; then $Z=\lim_{\Delta\tau\to0}Z_{\Delta\tau}$.

The local HS identities will be exact for $Z_{\Delta\tau}$.

### 3.3 Two physical bonds, written out

For the bond part alone, take physical bonds $a,b$ and the ordered list

$$
(\hat h_{a,+},\hat h_{a,-},\hat h_{b,+},\hat h_{b,-}).
$$

The explicit product is

$$
\begin{aligned}
e^{-\Delta\tau\hat H_{\mathrm{bond}}}\approx{}&
e^{-\delta_\tau\hat h_{a,+}}
e^{-\delta_\tau\hat h_{a,-}}
e^{-\delta_\tau\hat h_{b,+}}
e^{-\delta_\tau\hat h_{b,-}}\\
&\times e^{-\delta_\tau\hat h_{b,-}}
e^{-\delta_\tau\hat h_{b,+}}
e^{-\delta_\tau\hat h_{a,-}}
e^{-\delta_\tau\hat h_{a,+}}.
\end{aligned}
$$

To obtain it, first split $h_{a,+}$ from the other three terms, then split $h_{a,-}$ from the remaining two, then split $h_{b,+}$ from $h_{b,-}$. The central two identical exponentials combine exactly into $e^{-\Delta\tau h_{b,-}}$.

This is one particular second-order ordering. First splitting the two complete physical bonds and then splitting their directions gives a different product, including quarter-steps. We do not use that alternative in the code snippets below.

### 3.4 Which steps are approximations?

| Operation | Status |
|---|---|
| Rewrite a bond as $h_++h_-$ | Exact |
| Split the exponential of noncommuting local terms | Trotter approximation |
| Split on-site density terms across sites/components | Exact: they commute |
| Manipulate commuting $D_1,D_2$ inside one directed term | Exact |
| Insert either local HS identity | Exact |
| Replace the fermion trace by determinants | Exact for the resulting one-body products |

## 4. On-site auxiliary field

Suppress the site and component labels. Set

$$
g=\delta_\tau|U|,\qquad
\hat\rho=\hat n_\uparrow+\hat n_\downarrow-1.
$$

Since $n_\sigma^2=n_\sigma$,

$$
\hat n_\uparrow\hat n_\downarrow
=\frac{\hat\rho^2+\hat\rho}{2}.
$$

The eigenvalues of $\rho$ are $-1,0,+1$. Therefore the binary identity

$$
e^{g\hat\rho^2/2}
=\frac12\sum_{s=\pm1}e^{\lambda s\hat\rho},
\qquad \cosh\lambda=e^{g/2},
$$

is exact: both sides are one for $\rho=0$ and $e^{g/2}$ for $\rho=\pm1$.

Define the exponent

$$
\nu_s=\frac g2+\lambda s.
$$

The unshifted on-site interaction becomes

$$
\boxed{
e^{-\delta_\tau U\hat n_\uparrow\hat n_\downarrow}
=\sum_{s=\pm1}w_U(s)
e^{\nu_s\hat n_\uparrow}e^{\nu_s\hat n_\downarrow},
\qquad w_U(s)=\frac12e^{-\nu_s}.
}
$$

The positive weights sum to one. The scalar $w_U(s)$ belongs once to this field, not once per spin.

For either spin in the affected component, the single-particle factor is

$$
\boxed{
C_i(s)=e^{\nu_sE_{ii}}
=I+\left(e^{\nu_s}-1\right)E_{ii}.
}
$$

Thus the factor coefficient returned by the model is $v=e^{\nu_s}-1$. It is not the exponent $\nu_s$ itself.

For $U=-6$, $\nu_s=3\delta_\tau+\lambda s$ and $\lambda=\operatorname{arcosh}(e^{3\delta_\tau})$.

The deterministic $g/2$ contribution already accounts for the linear-density shift in this identity. The equivalent shifted-interaction convention would use $\widetilde\mu=\mu-U/2=-0.1$, but that convention must not be mixed with the unshifted formula used here.

## 5. Directed-bond auxiliary field

### 5.1 Fermion algebra gives a finite polynomial

For the orientation defined above, introduce the one-body operators

$$
\hat T_1=\sum_\sigma c^\dagger_{i1\sigma}c_{j1\sigma},
\qquad
\hat T_2=\sum_\sigma c^\dagger_{j2\sigma}c_{i2\sigma}.
$$

For one component, the two spin hopping bilinears commute and each squares to zero. Tracking the signs gives

$$
c^\dagger_{i\uparrow}c_{j\uparrow}
c^\dagger_{i\downarrow}c_{j\downarrow}
=c^\dagger_{i\uparrow}c^\dagger_{i\downarrow}
c_{j\downarrow}c_{j\uparrow}
=p_i^\dagger p_j.
$$

Consequently,

$$
\hat T_\alpha^2=2\hat D_\alpha,
\qquad \hat T_\alpha^3=0,
\qquad \hat D_\alpha^2=0.
$$

The even operators in different components commute. With $a=d\delta_\tau$ and $b=q\delta_\tau$,

$$
\begin{aligned}
e^{-\delta_\tau\hat h_+}
&=e^{a(\hat D_1+\hat D_2)+b\hat D_1\hat D_2}\\
&=(I+a\hat D_1)(I+a\hat D_2)(I+b\hat D_1\hat D_2)\\
&=I+a(\hat D_1+\hat D_2)+(a^2+b)\hat D_1\hat D_2.
\end{aligned}
$$

This polynomial is exact; it is not a truncation in $\delta_\tau$.

### 5.2 Match a finite sum of one-body propagators

Use $\xi$ for the fixed bond amplitude, reserving `x` for a stored field value in the Python interface. Since $\hat T_\alpha^3=0$,

$$
e^{s\xi\hat T_\alpha}=I+s\xi\hat T_\alpha+\xi^2\hat D_\alpha.
$$

Averaging independent signs in the two components yields

$$
\frac14\sum_{s_1,s_2=\pm1}
e^{\xi(s_1\hat T_1+s_2\hat T_2)}
=I+\xi^2(\hat D_1+\hat D_2)+\xi^4\hat D_1\hat D_2.
$$

Add an inactive choice with coefficient $1-\pi$. Matching the target requires

$$
\pi\xi^2=d\delta_\tau,\qquad
\pi\xi^4=d^2\delta_\tau^2+q\delta_\tau.
$$

Therefore

$$
\boxed{
\xi^2=d\delta_\tau+\frac qd,
\qquad
\pi=\frac{d^2\delta_\tau}{d^2\delta_\tau+q}.
}
$$

The exact identity is

$$
\boxed{
e^{-\delta_\tau\hat h_+}
=\sum_{\eta\in\mathcal E}w_B(\eta)
e^{\xi(\eta_1\hat T_1+\eta_2\hat T_2)},
}
$$

where

$$
\mathcal E=\{(0,0),(1,1),(1,-1),(-1,1),(-1,-1)\},
$$

$$
w_B(\eta)=\begin{cases}
1-\pi,&\eta=(0,0),\\
\pi/4,&\eta=(\pm1,\pm1).
\end{cases}
$$

The reverse-directed term uses the same identity with both hopping directions reversed.

### 5.3 Why the inactive state is present

For $\eta=(0,0)$ the one-body exponential is $e^0=I$. It acts as the identity on both components, including all their occupation states. It does not say the physical sites are empty or remove a bond from the Hamiltonian.

The four active states already generate an identity term. The inactive state supplies the extra adjustable mixture coefficient $\pi$. With only four equally weighted states at one amplitude, matching $\xi^2=d\delta_\tau$ would force the mixed coefficient to be $\xi^4=d^2\delta_\tau^2$, missing $q\delta_\tau$.

This is a property of the chosen construction, not a requirement that every HS decomposition contain a zero state. For $q=0$, $\pi=1$ and the inactive state has zero weight. For $d=0,q>0$, this parameterization is singular; it does not provide a separate pure-counterflow decoupling.

### 5.4 Read off the single-particle bond matrices

For $i\ne j$, $E_{ij}^2=0$. Hence

$$
\boxed{
R_1(\eta)=I+\xi\eta_1E_{ij},\qquad
R_2(\eta)=I+\xi\eta_2E_{ji}.
}
$$

In the two-site basis $(i,j)$,

$$
R_1=\begin{pmatrix}1&\xi\eta_1\\0&1\end{pmatrix},
\qquad
R_2=\begin{pmatrix}1&0\\\xi\eta_2&1\end{pmatrix}.
$$

The same matrix acts on both spins within each component. These are imaginary-time amplitude matrices, not transition-probability matrices.

There is no contradiction between $\hat T_\alpha^2\ne0$ and $E_{ij}^2=0$. The former acts on the two-spin Fock space and can move two electrons. The latter acts on the one-particle space of one spin.

## 6. Field storage and factor order

### 6.1 Four sector labels in the current interface

Use

```python
self.sectors = ((1, +1), (1, -1), (2, +1), (2, -1))
```

Each tuple is `(component, physical_spin)`. Every elementary matrix is identical for the two spins within a component, so $P_{\alpha\uparrow}=P_{\alpha\downarrow}$ for each field configuration.

Mathematically, only two distinct matrices are needed. However, the current sampler multiplies one determinant ratio per declared sector and has no determinant-multiplicity argument. Declare all four sectors to obtain both spin copies without changing the engine. Merely declaring sectors `(1, 2)` would omit the determinant squares. Sharing identical Green matrices is a possible later engine optimization, not part of this model interface.

### 6.2 Store both field families in one integer array

The engine expects `X.shape == (M, number_of_fields)`. Use a metadata list `self.fields` to say what each column means. The following convention is sufficient:

Site indices in the Python descriptors are zero-based, and `self.lattice.bonds` contains each physical undirected bond once.

| Descriptor | Meaning of stored `x` | Action |
|---|---|---|
| `("site", alpha, i, i)` | $s=-1,+1$ | On-site field at site $i$ in component $\alpha$ |
| `("bond", None, a, b)` | Integer code $0,1,2,3,4$ | Component 1 hops $b\to a$; component 2 hops $a\to b$ |

Decode bond codes using

```python
eta_values = np.array([
    [ 0,  0],   # code 0: inactive
    [ 1,  1],   # code 1
    [ 1, -1],   # code 2
    [-1,  1],   # code 3
    [-1, -1],   # code 4
], dtype=int)
```

The two coordinates are component amplitudes. Both physical spins share their component's coordinate.

### 6.3 Build the ordered local-factor list

Construct one pass containing all on-site descriptors, then both orientations of every physical bond. Append its reverse:

```python
one_pass = [
    ("site", alpha, i, i)
    for alpha in (1, 2)
    for i in range(self.N)
]
for i, j in self.lattice.bonds:
    one_pass.append(("bond", None, i, j))
    one_pass.append(("bond", None, j, i))

self.fields = one_pass + one_pass[::-1]
```

Every entry represents a half-duration interaction factor with $\delta_\tau=\Delta\tau/2$. Repeated descriptors on the two sides have **separate stored field values**. Do not copy one side's values onto the other.

This uncompressed choice gives

$$
N_{\mathrm{fields}}=4N+4N_b
$$

columns per slice: $4N$ binary and $4N_b$ categorical. The doubled count follows from this specific symmetric ordering.

In the current interface, column zero acts first. For fixed values $X_\ell$, write the elementary sector factors as $D_{\ell,0},\ldots,D_{\ell,n_f-1}$. Then

$$
\boxed{
V_{\ell,\alpha\sigma}
=D_{\ell,n_f-1,\alpha\sigma}\cdots D_{\ell,0,\alpha\sigma}.
}
$$

Later factors multiply on the left. The descriptor list is palindromic, but the sampled matrix factors on its two sides need not be equal.

`initial_field(M, rng)` should allocate an integer array and initialize each column with a value from that column's allowed support. It may use the normalized local prior weights. At $q=0$, exclude bond code zero because its weight is zero. Initialization does not replace subsequent determinant-weighted Monte Carlo sampling.

## 7. Slice matrices and partition function

The symmetric single-particle slice is

$$
B_{\ell,\alpha\sigma}=T V_{\ell,\alpha\sigma}T,
\qquad
P_{\alpha\sigma}=B_{M,\alpha\sigma}\cdots B_{1,\alpha\sigma}.
$$

Because all elementary factors and their order are identical for the two spins,

$$
P_{\alpha\uparrow}=P_{\alpha\downarrow}=P_\alpha.
$$

This equality holds configuration by configuration. It follows from our spin-independent HS representation, not merely from spin symmetry of the original Hamiltonian. For comparison, the repulsive Hubbard spin-channel field couples with opposite signs to the two spins.

Let $\mathbf s$ and $\boldsymbol\eta$ denote all field values across all slices and local-factor occurrences. The finite-step partition function is exactly

$$
\boxed{
Z_{\Delta\tau}
=\sum_{\mathbf s}\sum_{\boldsymbol\eta}
\left(\prod_{\mathrm{site\ occurrences}}w_U(s)\right)
\left(\prod_{\mathrm{bond\ occurrences}}w_B(\eta)\right)
\det(I+P_1)^2\det(I+P_2)^2.
}
$$

All scalar coefficients are nonnegative, and the determinant matrices are real. Therefore each configuration has nonnegative weight. No half-filling or bipartite-lattice condition enters this particular real-square argument.

The two components propagate separately at fixed fields, but they remain statistically coupled: a bond field activates both components together and enters their joint sampling weight.

### The sampler's kinetic convention

The current engine uses the full kinetic step $F=T^2$ before visiting the columns of each slice. Its working slice is

$$
\widetilde B_\ell=V_\ell F=V_\ell T^2.
$$

This is exactly similar to the symmetric slice:

$$
B_\ell=T\widetilde B_\ell T^{-1},\qquad
P=T\widetilde P T^{-1}.
$$

Consequently, $\det(I+P)=\det(I+\widetilde P)$. The use of $F=T^2$ in the engine does not introduce another Trotter approximation.

The Green matrices at these two boundaries are related by

$$
G_{\mathrm{sym}}=T G_{\mathrm{work}}T^{-1}.
$$

Their individual entries need not be equal. Use the engine's working boundary for its local update formulas; compare reference Green matrices at the same boundary. If deriving a measurement at the symmetric boundary, apply the corresponding transformation rather than silently equating the two Green matrices.

## 8. The two model methods

These are the transformation-dependent methods. The model also supplies `T`, `sectors`, and `initial_field(M, rng)` as required by the base class.

### 8.1 `factor(field, x, sector)` describes the current factor

The return value `(a, b, v)` represents

$$
\boxed{D_{\mathrm{old}}=I+vE_{ab}.}
$$

Return `None` for an identity factor. `field` is the column index, so the method first reads its descriptor from `self.fields[field]`.

| Field | Affected sector | Return value |
|---|---|---|
| Site $(i,\alpha)$ with value $s$ | Either spin of component $\alpha$ | $(i,i,e^{\nu_s}-1)$ |
| Same site field | Other component | `None` |
| Bond $(a,b)$ with value $\eta$ | Either spin of component 1 | $(a,b,\xi\eta_1)$ |
| Same bond field | Either spin of component 2 | $(b,a,\xi\eta_2)$ |
| Inactive bond $\eta=(0,0)$ | Every sector | `None` |

The local scalar weights $w_U,w_B$ are not multiplied into these matrices. They enter `field_ratio` when proposing a change.

### 8.2 `propose(field, x, rng)` describes a relative replacement

The method returns

```python
new_x, changes, field_ratio
```

For every affected sector,

```python
changes[sector] = (a, b, delta)
```

means

$$
\boxed{
D_{\mathrm{new}}D_{\mathrm{old}}^{-1}=I+uE_{ab},
\qquad\text{the returned `delta` is }u.
}
$$

The name `delta` in this API is an update coefficient. It is not the time step $\Delta\tau$ or local duration $\delta_\tau$.

The scalar return value is

$$
\boxed{
\mathrm{field\_ratio}
=\frac{w(x')}{w(x)}
\frac{q_{\mathrm{prop}}(x\mid x')}{q_{\mathrm{prop}}(x'\mid x)}.
}
$$

Here $q_{\mathrm{prop}}$ is a proposal probability, unrelated to the Hamiltonian coupling $q$. The sampler supplies the fermion determinant ratios. Do not include them in `field_ratio`.

### On-site proposal

Use the deterministic flip $s'=-s$. It is symmetric. Since diagonal exponentials multiply by adding their exponents,

$$
C_i(s')C_i(s)^{-1}
=I+\left[e^{\nu_{s'}-\nu_s}-1\right]E_{ii}.
$$

Thus

$$
\boxed{
u_U=e^{\lambda(s'-s)}-1,
\qquad
\mathrm{field\_ratio}=\frac{w_U(s')}{w_U(s)}
=e^{\lambda(s-s')}.
}
$$

Return the same `(i, i, u_U)` change for both spins of the affected component. The scalar ratio appears once, not squared.

Notice that $u_U$ is not generally $v(s')-v(s)$. It is the relative multiplicative change.

### Bond proposal

Choose uniformly among the other allowed codes with positive weight. For $q>0$ this gives four alternatives; at $q=0$ use the other three active codes. The support size is fixed, so the proposal is symmetric.

For one component let $g=\xi\eta_\alpha$ and $g'=\xi\eta'_\alpha$. Since $E_{ab}^2=0$ for $a\ne b$,

$$
(I+gE_{ab})^{-1}=I-gE_{ab},
$$

$$
\boxed{
(I+g'E_{ab})(I+gE_{ab})^{-1}
=I+(g'-g)E_{ab}.
}
$$

Therefore

$$
\boxed{
u_{B,\alpha}=\xi(\eta'_\alpha-\eta_\alpha),
\qquad
\mathrm{field\_ratio}=\frac{w_B(\eta')}{w_B(\eta)}.
}
$$

For component 1 use entry $(a,b)$; for component 2 use $(b,a)$. Supply each nonzero change for both physical spins. Components whose amplitude did not change can be omitted from `changes`.

For the symmetric proposal, the scalar ratios are

| Move | `field_ratio` |
|---|---:|
| Active code to another active code | $1$ |
| Inactive to active | $\pi/[4(1-\pi)]$ |
| Active to inactive | $4(1-\pi)/\pi$ |

The last two rows apply when $q>0$. At $q=0$ the inactive state is outside the sampling support.

`propose()` should describe the move without changing `X`. The engine commits `new_x` only after acceptance.

## 9. Minimal code for the two methods

The following snippets are methods and constructor setup for a subclass of `afqmc.model.Model`. Import NumPy in the model module:

```python
import numpy as np
```

The constructor receives the lattice and physical parameters, sets `self.lattice`, `self.N`, `self.t`, `self.U`, `self.mu`, `self.d`, `self.q`, and `self.dtau`, computes `self.T` as in section 2, and builds `self.fields` and the four tuple sectors as in section 6. The coefficient setup below also runs in that constructor:

```python
local_dtau = 0.5 * self.dtau
self.onsite_shift = 0.5 * local_dtau * abs(self.U)
self.lam = np.arccosh(np.exp(self.onsite_shift))
self.bond_amplitude = np.sqrt(self.d * local_dtau + self.q / self.d)
self.bond_probability = (
    self.d**2 * local_dtau / (self.d**2 * local_dtau + self.q)
)

self.eta_values = np.array([
    [0, 0], [1, 1], [1, -1], [-1, 1], [-1, -1]
], dtype=int)
p = self.bond_probability
self.eta_weights = np.array([1 - p, p / 4, p / 4, p / 4, p / 4])
self.eta_support = np.flatnonzero(self.eta_weights > 0)
```

All local factors use the same half-duration in this particular ordering. If the ordering is changed to contain other durations, these parameters must instead be evaluated for each occurrence's actual duration.

### `factor`

```python
def factor(self, field, x, sector):
    """Return (a, b, v) for the current factor I + v E_ab."""
    kind, component, a, b = self.fields[field]
    alpha, _spin = sector
    x = int(x)

    if kind == "site":
        if alpha != component:
            return None
        v = np.expm1(self.onsite_shift + self.lam * x)
        return a, a, v

    eta = self.eta_values[x]
    v = self.bond_amplitude * eta[alpha - 1]
    if v == 0:
        return None
    if alpha == 1:
        return a, b, v
    return b, a, v
```

### `propose`

```python
def propose(self, field, x, rng):
    """Describe a trial field change; do not modify X here."""
    kind, component, a, b = self.fields[field]
    x = int(x)

    if kind == "site":
        new_x = -x
        delta = np.expm1(self.lam * (new_x - x))
        changes = {
            sector: (a, a, delta)
            for sector in self.sectors
            if sector[0] == component
        }
        field_ratio = np.exp(self.lam * (x - new_x))
        return new_x, changes, field_ratio

    alternatives = self.eta_support[self.eta_support != x]
    new_x = int(rng.choice(alternatives))
    old_eta = self.eta_values[x]
    new_eta = self.eta_values[new_x]

    changes = {}
    for sector in self.sectors:
        alpha, _spin = sector
        delta = self.bond_amplitude * (
            new_eta[alpha - 1] - old_eta[alpha - 1]
        )
        if delta != 0:
            row, col = (a, b) if alpha == 1 else (b, a)
            changes[sector] = (row, col, delta)

    field_ratio = self.eta_weights[new_x] / self.eta_weights[x]
    return new_x, changes, field_ratio
```

These methods require only real numbers and local factor descriptors, matching the current generic engine. They do not form full slice matrices or calculate determinants.

### Initial field values

The remaining abstract method can initialize the fields from their local priors:

```python
def initial_field(self, M, rng):
    X = np.empty((M, len(self.fields)), dtype=int)
    site_values = np.array([-1, +1])
    site_weights = 0.5 * np.exp(
        -self.onsite_shift - self.lam * site_values
    )
    site_weights /= site_weights.sum()

    for field, (kind, _component, _a, _b) in enumerate(self.fields):
        if kind == "site":
            X[:, field] = rng.choice(site_values, size=M, p=site_weights)
        else:
            weights = self.eta_weights[self.eta_support]
            weights = weights / weights.sum()
            X[:, field] = rng.choice(self.eta_support, size=M, p=weights)
    return X
```

The normalized probabilities here set an initial configuration. The accepted chain subsequently samples the full determinant-weighted distribution.

### Example: inactive to opposite-sign active fields

For a descriptor `("bond", None, i, j)`, consider code $0\to2$, meaning $(0,0)\to(1,-1)$. The current factors are identities. The proposed changes are

```python
changes = {
    (1, +1): (i, j, +bond_amplitude),
    (1, -1): (i, j, +bond_amplitude),
    (2, +1): (j, i, -bond_amplitude),
    (2, -1): (j, i, -bond_amplitude),
}
field_ratio = p / (4 * (1 - p))
```

The spins share amplitudes. The components use opposite bond orientations. The prior ratio is included once.

## 10. Green updates and propagation

The sampler uses the convention

$$
G_{ij}=\langle c_i c_j^\dagger\rangle_X,
\qquad G=(I+P_{\mathrm{cut}})^{-1},
$$

where $P_{\mathrm{cut}}$ is the product arranged at the current cyclic boundary.

The current engine crosses the old local factor before proposing a change. If the product before crossing is $A D_{\mathrm{old}}$, crossing gives $P_{\mathrm{cut}}=D_{\mathrm{old}}A$ and

$$
G\longleftarrow D_{\mathrm{old}}G D_{\mathrm{old}}^{-1}.
$$

The replacement then acts on the left:

$$
P_{\mathrm{cut}}'
=D_{\mathrm{new}}A
=(D_{\mathrm{new}}D_{\mathrm{old}}^{-1})P_{\mathrm{cut}}
=(I+uE_{ab})P_{\mathrm{cut}}.
$$

This is precisely why `propose()` returns the relative factor $D_{\mathrm{new}}D_{\mathrm{old}}^{-1}$.

### Determinant ratio and accepted update

For one sector, the matrix determinant lemma gives

$$
\boxed{
r=\frac{\det(I+P_{\mathrm{cut}}')}{\det(I+P_{\mathrm{cut}})}
=1+u(\delta_{ab}-G_{ba}).
}
$$

For a bond, $a\ne b$, so $r=1-uG_{ba}$. For an on-site change, $r=1+u(1-G_{aa})$.

On acceptance, the Sherman–Morrison identity gives

$$
\boxed{
G'=G-\frac{u}{r}(G e_a)\left[e_b^T(I-G)\right].
}
$$

The ratio uses one Green entry; the accepted update is an outer product and costs $O(N^2)$. The engine multiplies the ratios from `changes` together with `field_ratio`. With four sectors this automatically produces $r_1^2r_2^2$ for a bond proposal. Individual sector ratios may be negative; the combined physical ratio is nonnegative.

For asymmetric proposals, the proposal correction belongs in `field_ratio` as defined above. Do not set it to one merely because the auxiliary-field weights are normalized.

### Numerical stability

Green propagation and rank-one updates avoid rebuilding the whole imaginary-time product at every local proposal. They do not remove floating-point drift or the ill-conditioning of long products. Use the sampler's stabilized reconstruction and verify the reconstruction interval for this model; an interval tested for Hubbard is not automatically adequate here. See [Bauer](https://arxiv.org/abs/2003.05286) for stabilization of DQMC products and Green functions.

No numerical performance benchmark for this counterflow implementation is claimed by this README.

## 11. Small checks before production runs

These checks separate algebra, interface conventions, and time discretization:

1. **On-site identity:** evaluate both sides for the four occupations $(n_\uparrow,n_\downarrow)=(0,0),(1,0),(0,1),(1,1)$.
2. **Directed-bond identity:** on the full two-site, two-component, two-spin Fock space, compare the interacting exponential with the five-state sum. This space has $2^8=256$ states and retains all fermionic signs.
3. **Factor versus proposal:** for every supported local transition and sector, verify $D(x')=[I+uE_{ab}]D(x)$ using the returned tuples. Check the on-site case separately: its relative coefficient is not a difference of factor coefficients.
4. **Scalar ratios:** check on-site flips, active-to-active, inactive-to-active, and reverse bond moves. Confirm that scalar ratios appear once and spin determinant factors appear twice.
5. **Working boundary:** compare direct small-matrix determinant ratios and Green updates at the same cyclic boundary used by the engine. Also check $P_{\mathrm{sym}}=T P_{\mathrm{work}}T^{-1}$.
6. **Finite-step convergence:** on a tiny complete system, compare with exact diagonalization and reduce $\Delta\tau$. The symmetric factorization should show second-order convergence once other errors are controlled.
7. **Stabilization:** compare propagated and rebuilt Green matrices and check that observables agree when the reconstruction interval is shortened.

For a first implementation, retain all four sector labels, keep the half-factor ordering explicit, and use the existing generic sampler. This makes the matrix formulas above directly checkable against the code.

## 12. References

- A. Golic, E. Babaev and J. Carlström, [*Demonstration of a fermion Quadrupling Condensate via Quantum Monte Carlo Simulation*](https://arxiv.org/abs/2605.00137). Source of the Hamiltonian and reference parameter point. The directed-bond AFQMC identity above is derived explicitly in this document; it is not attributed to that paper's simulation algorithm.
- J. E. Hirsch, [*Discrete Hubbard–Stratonovich transformation for fermion lattice models*](https://doi.org/10.1103/PhysRevB.28.4059), and its [erratum](https://doi.org/10.1103/PhysRevB.29.4159). Background on discrete auxiliary-field transformations.
- C. Bauer, [*Fast and stable determinant quantum Monte Carlo*](https://arxiv.org/abs/2003.05286). Numerical stabilization of matrix products and Green functions.
- [AFQMC repository interface at commit `acd9f5b`](https://github.com/JinhaoR/Auxiliary-Field-Quantum-Monte-Carlo/blob/acd9f5bef39a1faca546a1ff65e8ba76224308e9/README.md), [base model](https://github.com/JinhaoR/Auxiliary-Field-Quantum-Monte-Carlo/blob/acd9f5bef39a1faca546a1ff65e8ba76224308e9/afqmc/model.py), and [sampler](https://github.com/JinhaoR/Auxiliary-Field-Quantum-Monte-Carlo/blob/acd9f5bef39a1faca546a1ff65e8ba76224308e9/afqmc/monte_carlo.py). Sources for method signatures, sector weights, multiplication order, and the Green boundary convention.
