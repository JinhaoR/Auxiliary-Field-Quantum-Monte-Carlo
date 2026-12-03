# Stabilizing the AFQMC sweep

The shipped Hubbard example was using incorrect Metropolis probabilities. With a pivoted QR rebuild every five slices, the largest absolute probability error in 63 checked default proposals fell below $4\times10^{-13}$. Caching short products and using a BLAS rank-one update brought the stabilized sweep down to 48 ms on this machine, compared with 52 ms for the original.

## What went wrong

I ran the sampler from `ed0aa2d` with $L=8$, $t=1$, $U=4$, $\beta=4$, $M=40$ and seed 1234. For each checked proposal I independently computed the old and proposed determinant weights on the **same fields**. At zero-based slice 28, field 0, I got 0.34058 from the old sampler and 0.62566 from the reference. Both rejected the draw 0.96446 on this machine. At slice 34, field 0, the sampler returned **−2.56450** while the reference gave **2.47085**. The draw 0.81231 should have been accepted.

Two operations lose accuracy. First, multiplying all 40 slices together makes some directions so large that smaller ones disappear in floating-point arithmetic. Solving for $G=(I+P)^{-1}$ afterward cannot recover them. Second, carrying $G$ across successive fields and slices amplifies small initial and rounding errors. Repeating the sweep with independently accurate initial and final matrices isolated this second effect. The final measurement error was only $8.4\times10^{-15}$, even though the worst sampled acceptance-probability error inside that sweep was 0.341.

## Changes on this branch

The sampler factors a sequence of short products using column-pivoted QR, storing the scales separately. It solves a scaled system for $G$ without forming the full product. Every five slices and after the final partial group it rebuilds at the **current cyclic cut**, including all accepted flips. The field order, scalar weights, proposal probabilities, spin determinants, random-number draws per proposal and symmetric measurement convention are preserved. The optional keyword `simulate(..., rebuild_interval=5)` controls the spacing. Model and observable implementations use the existing interface. [QR implementation](afqmc/stabilization.py) · [Sampler](afqmc/monte_carlo.py) · [Background on pivoted QR in determinant QMC](https://arxiv.org/abs/2003.05286)

The sampler checks the **combined** ratio before the Metropolis draw. Two negative sector ratios can produce a valid positive ratio. A zero combined weight rejects, while a negative, nonreal, nonfinite or detected underflowed combined ratio raises an error. At each checkpoint the sampler also checks the largest absolute element of the propagated-minus-rebuilt matrix, divided by the greater of one and the largest absolute rebuilt entry. Drift over $10^{-8}$ aborts the run so it can be restarted with shorter groups. This threshold caught drift of $4.3\times10^{-7}$ on the first default sweep when the interval was deliberately increased to 20.

## Independent checks

The reference builds a block-cyclic linear system from products of at most three steps. Its first inverse block gives $G$, and signed log determinants before and after the flip give the weight ratio independently of Sherman–Morrison. For local checks it splits the current slice just after the selected field. For measurements it builds symmetric slices directly. The table gives maximum **absolute** errors. Matrix errors are maxima over entries and sectors. Each method follows its own Markov trajectory. [Reproducible checks](analysis/check_stability.py)

| Model and method | Proposals checked | Local $G$ | Weight ratio | Acceptance probability | Measurement $G$ | Wrong decisions |
|---|---:|---:|---:|---:|---:|---:|
| Default, original, first sweep | 21 | 29.4 | 5.04 | 1.00 | 0.00142 | 1 |
| Default, reference rebuild only at sweep ends | 21 | 91.8 | 0.957 | 0.341 | 8.44e−15 | 0 |
| Default, stabilized, first three sweeps | 63 | 5.17e−12 | 1.43e−12 | 3.77e−13 | 7.73e−14 | 0 |
| Hubbard, $L=2,U=4,M=7,\Delta\tau=0.12$, all proposals over two sweeps | 56 | 1.73e−14 | 1.20e−14 | 6.83e−15 | 8.40e−16 | 0 |
| Two noncommuting bond shears, biased scalar weights, $M=7$, all proposals over two sweeps | 28 | 1.44e−15 | 8.88e−16 | 3.89e−16 | 1.94e−16 | 0 |
| Hubbard, $L=4,U=8,\beta=12,M=120$, three sampled cuts per sweep | 9 | 6.55e−12 | 4.18e−13 | 2.25e−13 | 6.00e−14 | 0 |

For $U=0,L=4,\beta=4$, the measured matrix agreed with the analytic Fermi function of the hopping matrix to $1.89\times10^{-15}$. Repeated seeded interacting runs produced identical arrays. Separate checks exercised two negative sector ratios, zero weight, invalid total ratios and a deliberately corrupted propagated matrix.

The full default example completed 1,000 thermalization and 1,000 measurement sweeps. The saved arrays reloaded with all entries finite, including the $1000\times64\times64$ spin correlations. Mean density was 1.000000, double occupancy **0.135342** and $S_{\rm AF}=0.816233$. The estimated sampling error on double occupancy was 0.000366 from 20 contiguous batches of 50. The old tracked run gave −14.16034. I ran the new example in a temporary output directory to preserve that comparison.

## Runtime and recommendation

The benchmark runs the same default model, seed and all four observables, with one BLAS thread, two warmup sweeps and eight measured sweeps. Times below are medians over three fresh runs on Windows x64, Python 3.12.10, NumPy 2.4.6 and SciPy 1.18.1. Setup includes the model, initial fields and initial Green matrices. The sweep times include measurement and exclude setup, warmup, file I/O and profiling. There is no JIT compilation. [Benchmark and profile](analysis/benchmark.py)

| Implementation | Setup (ms) | Measured sweep (ms) |
|---|---:|---:|
| Original | 8.1 | 51.5 |
| QR every five slices, rebuild every group product from the fields | 10.6 | 129.2 |
| Recompute only the just-visited group | 10.5 | 70.2 |
| Also use BLAS for rank-one updates and scale diagonal factors directly | 11.3 | 47.7 |

In the uncached profile, group construction took 0.566 s of 1.168 s including its callees. Caching reduced the number of group constructions over eight sweeps from 1,024 to 128. BLAS eliminates an $N\times N$ outer-product temporary per accepted sector update. Together these changes give a **2.7× speedup over the first reliable implementation**. The small speed advantage over the original depends on hardware and acceptance rate.

I recommend bringing the QR solve, periodic drift check, combined-ratio check and both measured optimizations into main together. Keep the independent checks for changes to the sampler. The default audit samples 21 of 2,560 proposals per sweep, and the cold test covers only three sweeps. The checkpoint comparison is a diagnostic rather than a bound on every intermediate probability. Very ill-conditioned individual slices or extremely large scales can exceed double precision. The QR work per sweep grows quadratically with the number of slice groups at fixed lattice size; cached left and right factorizations would be worth benchmarking for substantially longer imaginary times.

From the repository root, run `python -B -m analysis.check_stability` and `python -B -m analysis.benchmark`. Both use Git to read the reviewed sampler at its pinned revision. The tracked `data/hubbard.npz` contains the old unstable run. Running `python -m runs.hubbard` regenerates it.
