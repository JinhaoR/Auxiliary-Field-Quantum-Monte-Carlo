# Sign-free AFQMC for the fermion quadrupling model

The full fermionic Hamiltonian of Golic, Babaev and Carlström admits a positive auxiliary-field representation at the couplings in their Eq. (2). Decoupling both components on each directed bond together makes up-spin and down-spin fermions propagate through identical real matrices. This gives a squared determinant for each component, including away from half filling. On 8 and 18 sites, the full fermionic model favors counterflow at the paper's coupling. On 8 sites its relative drag changes from −0.195 to −0.734 when the correlated hopping increases from 1 to 3. Establishing two distinct transition temperatures still requires finite-size scaling. [Paper, v1](https://arxiv.org/html/2605.00137v1)

## Hamiltonian and comparison with the paper

Each honeycomb site has two components and two spins. Write $p^\dagger_{i\alpha}=c^\dagger_{i\alpha\uparrow}c^\dagger_{i\alpha\downarrow}$. Counting each undirected bond once, the grand-canonical Hamiltonian is

$$
\begin{aligned}
H={}&-t\sum_{\langle ij\rangle\alpha\sigma}(c^\dagger_{i\alpha\sigma}c_{j\alpha\sigma}+\mathrm{h.c.})
    +U\sum_{i\alpha}n_{i\alpha\uparrow}n_{i\alpha\downarrow}
    -\mu\sum_{i\alpha\sigma}n_{i\alpha\sigma}\\
   &-d\sum_{\langle ij\rangle\alpha}(p^\dagger_{i\alpha}p_{j\alpha}+\mathrm{h.c.})
    -q\sum_{\langle ij\rangle}(p^\dagger_{i1}p^\dagger_{j2}p_{i2}p_{j1}+\mathrm{h.c.}).
\end{aligned}
$$

We use $t=d=1,\ U=-6,\ \mu=-3.1,\ q=3$. The chemical potential belongs to the **unshifted** interaction above. A second set with $q=1$ probes the dependence on correlated hopping. The $q$ term moves two pairs in opposite directions, so a natural test is whether opposing boundary twists cost more free energy than equal twists.

The authors used a worldline worm algorithm. Fermionic exchange gives signed paths there. Their large-system estimates $T_{c1}=0.3192(13)$ and $T_{c2}\simeq0.805(1)$ come from the four-species hard-core boson comparison. They assessed the effect of Fermi statistics through smaller signed simulations. Their Fig. 3 also studies the dependence of relative drag on $q$. These distinctions matter when choosing a benchmark for a small fermionic cluster. [Paper, Figs. 1–3 and sign-problem appendix](https://arxiv.org/html/2605.00137v1)

## Positive auxiliary fields for the eight-fermion exchange

For one orientation of an undirected bond define

$$
X_\sigma=c^\dagger_{i1\sigma}c_{j1\sigma},\qquad
Y_\sigma=c^\dagger_{j2\sigma}c_{i2\sigma},\qquad
A=X_\uparrow X_\downarrow,\quad B=Y_\uparrow Y_\downarrow .
$$

The four one-particle transfers act on distinct flavors and commute. Each squares to zero. Consequently $A$ and $B$ are the two directed pair hops and $AB$ is precisely the directed exchange in Eq. (1), with a positive reordering sign. For time step $\delta$, put $h=\delta d,\ k=\delta q+h^2$. Nilpotence gives the exact local identity

$$
e^{\delta[d(A+B)+qAB]}=1+h(A+B)+kAB .
$$

Choose the identity with probability $1-p$, where $p=h^2/k$. With probability $p$, draw two independent, equiprobable signs $s,r$ and apply

$$
\prod_{\sigma}(1+s a X_\sigma)(1+r a Y_\sigma),
\qquad a=\sqrt{k/h}.
$$

Averaging over the signs retains $A,B,AB$. Their coefficients are $p a^2=h$ and $p a^4=k$. Each factor is the exponential of a one-body transfer because its square vanishes. For $d>0,\ q\geq0$, $0<p\leq1$. Applying one gate for each orientation supplies the forward and Hermitian-conjugate interactions, with both pair hops counted once per direction.

For the on-site attraction let $u=\delta |U|$ and $\cosh\lambda=e^{u/2}$. Draw $s=\pm1$ with probabilities $e^{-s\lambda}/(2\cosh\lambda)$ and give both spins the one-body factor $e^{(u/2+s\lambda)n_\sigma}$. On the empty, singly occupied and doubly occupied site the averaged factors are respectively $1,1,e^u$. The kinetic and chemical-potential matrices are real and spin independent at zero external flux. Therefore every field configuration has weight

$$
W[\phi]=w_{\rm fields}[\phi]\prod_{\alpha=1,2}\det(I+P_\alpha[\phi])^2\ \geq 0 ,
$$

where $P_\alpha$ is the time-ordered single-spin product in band $\alpha$. No particle-hole transformation or restriction on the common $\mu$ enters this proof. The local identity is exact for each $\delta$. Splitting the kinetic, on-site and successive directed bond gates introduces a Trotter error that vanishes as $\delta\to0$. Positivity at each step survives this limit. A full two-site, eight-mode operator check gives maximum absolute matrix-element errors $2.2\times10^{-16},\,1.7\times10^{-16},\,1.1\times10^{-16}$ at $\delta=0.025,0.1,0.2$. [Local operator test](check_gate.py)

## Numerical methods and observables

**Discrete-field AFQMC.** A heat-bath update enumerates the allowed field values and includes the change in both band determinants. The Green's functions are rebuilt at each time slice using a block solve with two partial products through β=2 and four at β=4. This limits propagation of the Green-function error seen in the original Hubbard sampler. We measure the off-site pair correlation averaged over bands and the counterflow quartet correlation between $Q_i=p^\dagger_{i1}p_{i2}$ and $Q_j^\dagger$. The two correlators have different normalizations. Comparing their magnitudes at a single distance cannot decide which order survives at long distance. [AFQMC implementation](afqmc.py)

**Continuous-time determinant check.** Expanding the interaction gives vertices with coefficients $|U|,d,q$. Within each vertex the one-spin operator is respectively a density, a directed transfer or a product of two opposite transfers on different bands. The other spin contributes an identical operator. At zero flux each term is therefore a product of squared real free-fermion traces, which we evaluate using Wick determinants. This second sampler avoids time discretization and measures the same flux response. It uses both single-vertex and inverse-transfer-pair updates. [Continuous-time implementation](ctint.py) · [Interaction-expansion method](https://doi.org/10.1103/PhysRevB.72.035122)

**Boundary response.** We twist the *pair phase* around the first primitive cycle of the periodic lattice. Each electron crossing the seam acquires phase $\theta_\alpha/2$, each pair $\theta_\alpha$, and a pair exchange $\theta_1-\theta_2$, with the sign reversed for the reverse crossing. Define $Z_\pm=Z(\theta,\pm\theta)$. Both samplers draw fields or vertices at zero twist and evaluate

$$
K_\pm(\theta)=\frac{2}{\beta\theta^2}\left[1-\operatorname{Re}\frac{Z_\pm}{Z(0,0)}\right],\qquad \theta=0.1.
$$

In the small-angle limit these are the coflow and counterflow curvatures of the grand potential. At finite angle the distinction is measurable on the smallest cluster, so we compare Monte Carlo with the exact finite-angle estimator there. The twist multiplies the kinetic *and* interaction terms. Finite-twist determinants can be complex, and the estimator retains their phases. The sampling measure stays real and nonnegative. Values below are raw first-cycle responses in units of $t$. Geometry affects the absolute curvatures, and the common geometry factor cancels in $(K_+-K_-)/(K_++K_-)$.

**Geometry.** The two-site $1\times1$ primitive-cell torus has three distinct links between the same two sites, one of which crosses the measured seam. The $2\times1$ strip has four sites and a short transverse cycle. The $2\times2$ torus has eight sites, coordination three, and a maximum graph distance of three bonds. The paper uses approximately square samples and defines its linear size as $\sqrt{N_{\rm sites}}$. The eight-site calculation corresponds to $\sqrt8$ in that convention.

## What reproduces on small lattices

At $\beta=1.3$ ($T/t=0.769$), increasing the correlated hopping from $q=1$ to $q=3$ makes the eight-site relative drag substantially more negative. At the same temperature on 18 sites ($3\times3$ cells), counterflow still costs about six times as much as coflow. This is the finite-cluster counterpart of the ordering of the channels and the $q$ dependence in Fig. 3. That figure uses a much larger bosonic system; a pointwise match would require a comparison at the same size, geometry and statistics.

![Coflow and counterflow at two exchange strengths and two lattice sizes](counterflow.png)

| Fermion sites | $\beta$ | $q$ | Slices | $K_+$ coflow | $K_-$ counterflow | Relative drag |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1.3 | 1 | 26 | 0.764 ± 0.018 | 1.133 ± 0.021 | −0.195 ± 0.011 |
| 8 | 1.3 | 3 | 26 | 0.458 ± 0.010 | 2.991 ± 0.116 | −0.734 ± 0.009 |
| 8 | 1.3 | 3 | 52 | 0.503 ± 0.013 | 3.334 ± 0.112 | −0.738 ± 0.009 |
| 18 | 1.3 | 3 | 26 | 0.413 ± 0.018 | 2.544 ± 0.173 | −0.721 ± 0.018 |
| 8 | 2.0 | 3 | 40 | 0.475 ± 0.011 | 3.226 ± 0.101 | −0.743 ± 0.009 |
| 8 | 4.0 | 3 | 80 | 0.469 ± 0.013 | 3.193 ± 0.116 | −0.744 ± 0.010 |

Halving the time step moves the central estimates of the two eight-site curvatures by about 10% at $q=3$. Their *ratio* changes much less. At fixed time step the 8- and 18-site drag estimates agree within their sampling uncertainties. Coflow is still measurable on both lattices. These sizes provide no thermodynamic extrapolation.

Each flux point uses four independent seeds. For each column we quote the larger of two one-standard-error estimates, a jackknife over whole chains and a jackknife over contiguous 200-sweep batches. Both channels are removed together in calculating the drag error. With four chains, slow mixing and rare configurations can exceed those error estimates. They exclude Trotter, finite-angle and finite-size effects. The main eight-site runs use 500 discarded and 3,000 measured sweeps per seed. The 18-site run uses 300 and 1,200. [Main flux batches](afqmc_flux_batches.csv) · [Size and time-step checks](afqmc_flux_checks.csv) · [Low-temperature batches](afqmc_flux_cold.csv)

The low-temperature run also tests numerical stability. At $\beta=4$ the two-part Green-function rebuild gave a maximum absolute discrepancy of 0.299 between the propagated and rebuilt matrix entries. Repeating all four seeds with four shorter partial products reduced the maximum to $3.54\times10^{-7}$. The table uses the repeated runs. This diagnostic tests propagation error separately from statistical mixing.

### Independent exact checks

On the periodic two-site system the full Hilbert space has 256 states. We can trace the *same ordered slice gates* as the sampler, or diagonalize the Hamiltonian directly for the continuous-time limit. This gives independent targets for sampling and time discretization.

| Two-site method at $\beta=1.3,\ q=3,\ \theta=0.1$ | $K_+$ | $K_-$ |
|---|---:|---:|
| AFQMC, 26 slices | 1.417 ± 0.036 | 5.798 ± 0.107 |
| Exact trace, 26 slices | 1.46813 | 5.93738 |
| Exact trace, 104 slices | 1.45690 | 5.98989 |
| Exact thermal trace, continuous time | 1.45611 | 5.99334 |
| Continuous-time interaction expansion | 1.511 ± 0.037 | 5.978 ± 0.228 |

Taking the twist itself to zero gives exact two-site curvatures 1.46348 and 6.12218. At $q=0$ the two bands decouple, and their exact coflow and counterflow curvatures coincide at 1.59653. A separate single-open-bond calculation verified the on-site and transfer operators against the atomic limit and the infinite-temperature trace. At $\beta=1.3$ that dimer has density 0.99003 per site in each band and interaction energies $-\langle H_U\rangle=11.36030,\ -\langle H_d\rangle=1.56565,\ -\langle H_q\rangle=1.93277$ summed over the cluster. [One-cell and open-bond benchmarks](dimer.py)

The four-site strip has 65,536 states. We diagonalized the full Hamiltonian in sectors of fixed particle number for each flavor. At $\beta=1.3$ its zero-angle relative drag is −0.2001 at $q=1$ and −0.7494 at $q=3$. A second check repeats the paper's Fig. 4 observable, $\rho_{\mathrm{Fermi}}/\rho_{\mathrm{Bose}}-1$, on this strip. Changing exchange statistics keeps all four species hard-core and preserves all bond matrix-element magnitudes.

| Fig. 4 comparison at $q=3$ | Four-site fermions | Four-site hard-core bosons | Four-site relative change | Paper |
|---|---:|---:|---:|---:|
| Coflow, $\beta=4$ | 0.13557 | 0.17672 | −23.29% | −3% to −4% |
| Counterflow, $\beta=1.3$ | 0.94896 | 0.96025 | −1.18% | +0.1% to +0.4% |

The cluster reproduces the greater sensitivity of low-temperature coflow to particle statistics. It misses both reported magnitudes, and the small counterflow correction even has the opposite sign. Its short transverse period and parallel links make this an especially severe finite-size test. [Four-site benchmark](four_sites.py) · [Paper, Fig. 4](https://arxiv.org/html/2605.00137v1)

### Pair and quartet correlations

At the maximum distance on eight sites, both correlations increase between the high-temperature run and $\beta=1.3$. Values below use $q=3,\ \delta=0.05$, are averaged over all site pairs at graph distance three, and quote the standard error across four seed means.

| $\beta$ | Pair correlation | Counterflow quartet correlation |
|---:|---:|---:|
| 0.4 | 0.0180 ± 0.0017 | 0.0133 ± 0.0058 |
| 1.3 | 0.1184 ± 0.0063 | 0.0566 ± 0.0069 |
| 2.0 | 0.1094 ± 0.0044 | 0.0768 ± 0.0139 |

At $\beta=0.8$ on two sites, 32-slice AFQMC gives a pair correlation of $0.3936(27)$ and quartet correlation of $0.2845(88)$. Exact traces at that step give 0.39376 and 0.29069. The 16-slice quartet estimate, $0.2776(19)$, missed its exact target of 0.29269 by much more than its nominal sampling error. This is an empirical reason to treat quartet error bars cautiously even with positive weights. [Per-seed correlations, densities, and exact time-step checks](afqmc_pilot.csv)

### Continuous-time cross-check on eight sites

For four seeds at each point, we discarded 80,000 proposed updates per seed and retained 4,000 measurements spaced by 100 proposals. At $\beta=1.3,\ q=1$ the continuous-time estimates are $K_+=0.745(67),\ K_-=1.441(412)$. At $q=3$ they are $0.861(141),\,2.189(563)$. At $\beta=2,\ q=3$ they are $0.697(200),\,1.690(558)$. The mean favors counterflow at all three points. Quantitative agreement between samplers is unresolved on eight sites, particularly for coflow at $\beta=1.3,\ q=3$. The four continuous-time counterflow chain means there range from 1.09 to 3.59. Both chain mixing and time discretization matter when comparing these numbers. [Continuous-time batches and vertex counts](ctint_batches.csv)

## Prospects for reproducing the phase diagram

The strongest result is the existence of positive **fermionic** weights for the full model. The numerical result worth pursuing is the large, reproducible change in relative drag with $q$. These small clusters establish neither a vanishing thermodynamic coflow stiffness nor algebraic quartet order. Reproducing two BKT transitions would require temperature sweeps on successively larger, fixed-aspect-ratio tori, a conversion from boundary curvature to the paper's stiffness convention, and finite-size scaling against the $2T/\pi$ and $8T/\pi$ jumps. The present data also leave open how efficiently the sampler mixes on those sizes. A useful next calculation would hold $\beta$ near 1.3, extend the size series at $q=3$, and check the absolute curvatures against finer time steps and longer independent chains before fitting any crossing.

## Reproducing the runs

Run the following PowerShell commands from the repository root. The runs used Python 3.12.10, NumPy 2.4.6, SciPy 1.18.1 and Numba 0.68.0. Matplotlib 3.11.2 generates the figure. The correlation campaign uses seeds 123, 456, 789 and 1024. The flux and continuous-time campaigns use 421–424. The CSV files contain seed means for the correlation runs, batch means for the response runs, and the Green-function drift where measured.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONPATH = 'src'
python -B src/models/quadrupling/check_gate.py
python -B src/models/quadrupling/dimer.py
python -B src/models/quadrupling/four_sites.py
python -B src/models/quadrupling/run_afqmc_pilot.py
python -B src/models/quadrupling/run_flux.py
python -B src/models/quadrupling/run_flux.py --size-check
python -B src/models/quadrupling/run_flux.py --cold
python -B -m models.quadrupling.run_ctint
python -B src/models/quadrupling/plot_pilot.py
```

For a short single-chain check with all interactions enabled, run `python -B src/models/quadrupling/afqmc.py --cells 2 --beta 1.3 --slices 26 --warmup 25 --measure 100 --seed 421 --twist 0.1`. The full campaign scripts specify the production settings above.
