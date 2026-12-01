"""Small honeycomb finite-temperature auxiliary-field run for arXiv:2605.00137."""

import argparse
import sys
from pathlib import Path

import numpy as np
from numba import njit
from scipy.linalg import expm
from scipy.sparse.csgraph import shortest_path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lattice import HoneycombLattice


def directed_gates(bonds, n, dt, d, q, U):
    """Return rank-one factors and field probabilities for each spin block."""
    ngates = 2 * n + 2 * len(bonds)
    target = np.zeros((ngates, 2), dtype=np.int64)
    source = target.copy()
    value = np.zeros((ngates, 5, 2))
    prior = np.zeros((ngates, 5))
    strength = -dt * U
    coupling = np.arccosh(np.exp(strength / 2))
    for band in range(2):
        for site in range(n):
            gate = band * n + site
            target[gate, band] = source[gate, band] = site
            for state, sign in enumerate((-1, 1)):
                prior[gate, state] = np.exp(-sign * coupling) / (2 * np.cosh(coupling))
                value[gate, state, band] = np.expm1(strength / 2 + sign * coupling)
    h = dt * d
    k = dt * q + h**2
    amplitude = np.sqrt(k / h)
    active = h**2 / k
    gate = 2 * n
    for i, j in bonds:
        for a, b in ((i, j), (j, i)):
            target[gate] = (a, b)
            source[gate] = (b, a)
            prior[gate] = (1 - active, *(4 * [active / 4]))
            for state, signs in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1)), 1):
                value[gate, state] = amplitude * np.array(signs)
            gate += 1
    return target, source, value, prior


@njit
def slice_blocks(fields, kinetic, target, source, value):
    blocks = np.stack((kinetic, kinetic))
    for gate, state in enumerate(fields):
        for band in range(2):
            a, b = target[gate, band], source[gate, band]
            blocks[band, a] += value[gate, state, band] * blocks[band, b]
    return blocks


@njit
def cyclic_system(blocks, cut, band, chunks):
    """Block elimination gives I + the ordered product at this time cut."""
    m, _, n, _ = blocks.shape
    eye = np.eye(n, dtype=blocks.dtype)
    system = np.eye(chunks * n, dtype=blocks.dtype)
    for j in range(chunks):
        part = eye.copy()
        for offset in range(j * m // chunks, (j + 1) * m // chunks):
            part = blocks[(cut + offset) % m, band] @ part
        row = (j + 1) % chunks
        system[row*n:(row+1)*n, j*n:(j+1)*n] = part if row == 0 else -part
    return system


@njit
def rebuild(blocks, cut, chunks):
    """Extract the equal-time Green matrix from the block cyclic system."""
    n = blocks.shape[2]
    greens = np.empty((2, n, n))
    rhs = np.zeros((chunks * n, n))
    rhs[:n] = np.eye(n)
    for band in range(2):
        greens[band] = np.linalg.solve(cyclic_system(blocks, cut, band, chunks), rhs)[:n]
    return greens


@njit
def sample_gate(greens, old, target, source, value, prior):
    # Advance to the cut after the current field, then sample its conditional law.
    for band in range(2):
        g = greens[band]
        a, b = target[band], source[band]
        v = value[old, band]
        g[a] += v * g[b]
        inv = -v / (1 + v) if a == b else -v
        g[:, b] += inv * g[:, a]
    weight = prior.copy()
    delta = np.empty((5, 2))
    ratio = np.empty((5, 2))
    for state in range(5):
        for band in range(2):
            a, b = target[band], source[band]
            v = value[old, band]
            change = value[state, band] - v
            if a == b:
                change /= 1 + v
            delta[state, band] = change
            ratio[state, band] = 1 + change * ((a == b) - greens[band, b, a])
            weight[state] *= ratio[state, band]**2
    state = np.searchsorted(np.cumsum(weight), np.random.random() * weight.sum(), side="right")
    if state != old:
        for band in range(2):
            a, b = target[band], source[band]
            g = greens[band]
            row = -g[b].copy()
            row[b] += 1
            g -= (delta[state, band] / ratio[state, band]) * np.outer(g[:, a], row)
    return state


@njit
def observe(greens, distance):
    n = distance.shape[0]
    out = np.zeros(5)
    out[0] = 1 - (np.trace(greens[0]) + np.trace(greens[1])) / (2 * n)
    far = distance.max()
    for shell, radius in enumerate((1, far)):
        count = 0
        for i in range(n):
            for j in range(n):
                if distance[i, j] == radius:
                    c1, c2 = greens[0, j, i], greens[1, j, i]
                    out[1 + 2 * shell] += (c1**2 + c2**2) / 2
                    out[2 + 2 * shell] += (c1 * greens[1, i, j])**2
                    count += 1
        out[1 + 2 * shell:3 + 2 * shell] /= count
    return out


@njit
def log_traces(blocks, chunks):
    """Log of each band's single-spin fermion trace."""
    traces = np.empty(2, dtype=np.complex128)
    for band in range(2):
        phase, magnitude = np.linalg.slogdet(cyclic_system(blocks, 0, band, chunks))
        traces[band] = magnitude + 1j * np.angle(complex(phase))
    return traces


@njit
def flux_response(fields, blocks, twisted_kinetic, target, source, twisted_values, beta, twist, chunks):
    twisted = np.empty(blocks.shape, dtype=np.complex128)
    for l in range(len(fields)):
        twisted[l] = slice_blocks(fields[l], twisted_kinetic, target, source, twisted_values)
    log_ratios = 2 * (log_traces(twisted, chunks) - log_traces(blocks, chunks))
    co = log_ratios[0] + log_ratios[1]
    counter = log_ratios[0] + log_ratios[1].conjugate()
    return -2 * np.array([np.expm1(co).real, np.expm1(counter).real]) / (beta * twist**2)


@njit
def simulate(kinetic, inverse, distance, target, source, value, prior,
             slices, warmup, measure, seed, beta, twist, twisted_kinetic, twisted_values):
    np.random.seed(seed)
    n = kinetic.shape[0]
    fields = np.zeros((slices, len(prior)), dtype=np.int64)
    blocks = np.empty((slices, 2, n, n))
    for l in range(slices):
        for gate in range(len(prior)):
            fields[l, gate] = np.searchsorted(np.cumsum(prior[gate]), np.random.random())
        blocks[l] = slice_blocks(fields[l], kinetic, target, source, value)
    measurements = np.empty((measure, 7 if twist else 5))
    chunks = max(2, int(np.ceil(beta)))
    greens = rebuild(blocks, 0, chunks)
    drift = 0.
    for sweep in range(warmup + measure):
        total = np.zeros(5)
        for l in range(slices):
            rebuilt = rebuild(blocks, l, chunks)
            drift = max(drift, np.max(np.abs(rebuilt - greens)))
            greens = rebuilt
            if sweep >= warmup:
                total += observe(greens, distance)
            for b in range(2):
                greens[b] = kinetic @ greens[b] @ inverse
            for gate in range(len(prior)):
                fields[l, gate] = sample_gate(greens, fields[l, gate], target[gate],
                                               source[gate], value[gate], prior[gate])
            blocks[l] = slice_blocks(fields[l], kinetic, target, source, value)
        if sweep >= warmup:
            measurements[sweep - warmup, :5] = total / slices
            if twist:
                measurements[sweep - warmup, 5:] = flux_response(
                    fields, blocks, twisted_kinetic, target, source, twisted_values, beta, twist, chunks)
    return measurements, drift


def run(beta, slices, warmup, measure, seed, cells=2, q=3.0, d=1.0, U=-6.0, mu=-3.1, t=1.0,
        twist=0.0):
    lattice = HoneycombLattice(cells)
    adjacency = np.zeros((lattice.N, lattice.N))
    for i, j in lattice.bonds:
        adjacency[i, j] += 1
        adjacency[j, i] += 1
    distance = shortest_path(adjacency, directed=False, unweighted=True).astype(np.int64)
    dt = beta / slices
    kinetic = expm(dt * (t * adjacency + mu * np.eye(lattice.N)))
    gate_data = directed_gates(lattice.bonds, lattice.N, dt, d, q, U)
    # Gauge the same x-boundary in the kinetic, pair, and exchange terms.
    # At zero flux both spin blocks are identical and real. At finite flux
    # their determinants are identical and complex, hence the square above.
    twisted_adjacency = adjacency.astype(complex)
    twisted_values = gate_data[2].astype(complex)
    phase = np.exp(0.5j * twist)
    for y in range(cells):
        bond = 3 * cells * y + 1
        i, j = lattice.bonds[bond]
        twisted_adjacency[i, j] += phase - 1
        twisted_adjacency[j, i] += phase.conjugate() - 1
        gate = 2 * lattice.N + 2 * bond
        twisted_values[gate] *= np.array([phase, phase.conjugate()])
        twisted_values[gate + 1] *= np.array([phase.conjugate(), phase])
    twisted_kinetic = expm(dt * (t * twisted_adjacency + mu * np.eye(lattice.N)))
    return simulate(kinetic, np.linalg.inv(kinetic), distance, *gate_data,
                    slices, warmup, measure, seed, beta, twist, twisted_kinetic, twisted_values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name, kind, default in (("cells", int, 2), ("beta", float, 1.3), ("q", float, 3.),
                                ("slices", int, 14), ("warmup", int, 100),
                                ("measure", int, 400), ("seed", int, 123), ("twist", float, 0.)):
        parser.add_argument("--" + name, type=kind, default=default)
    args = parser.parse_args()
    samples, drift = run(**vars(args))
    print(vars(args), flush=True)
    print(f"Maximum absolute Green matrix drift across a slice: {drift:.3g}")
    labels = ["density per spin and band", "pair NN", "quartet NN", "pair far", "quartet far"]
    if args.twist:
        labels.extend(["coflow", "counterflow"])
    for label, mean in zip(labels, samples.mean(axis=0)):
        print(f"{label}: {mean:.9g}")
