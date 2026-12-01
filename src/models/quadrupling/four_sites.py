"""Exact pair-phase twist response on a periodic two-cell honeycomb strip."""

from collections import Counter
from itertools import product

import numpy as np
from scipy.special import logsumexp


def _sector_spectra(counts, n_cells, q, phases, hardcore_bosons):
    n = 2 * n_cells
    popcount = np.array([s.bit_count() for s in range(1 << n)])
    masks = [np.flatnonzero(popcount == count) for count in counts]
    flavors = np.array(list(product(*masks)))
    powers = 1 << (n * np.arange(4))
    states = flavors @ powers
    order = np.argsort(states)
    states = states[order]
    flavors = flavors[order]
    double = popcount[flavors[:, 0] & flavors[:, 1]] + popcount[flavors[:, 2] & flavors[:, 3]]
    h = np.diag((3.1 * sum(counts) - 6.0 * double).astype(complex))

    def transfer(hops, amplitude):
        # Each spin-conserving hop has even parity, so distinct flavors commute.
        eligible = np.ones(states.size, dtype=bool)
        parity = np.zeros(states.size, dtype=int)
        flip_mask = 0
        for flavor, dst, src in hops:
            eligible &= (flavors[:, flavor] & (1 << src)) != 0
            eligible &= (flavors[:, flavor] & (1 << dst)) == 0
            if not hardcore_bosons:
                lo, hi = sorted((src, dst))
                interior = (1 << hi) - (1 << (lo + 1))
                parity += popcount[flavors[:, flavor] & interior]
            flip_mask |= ((1 << src) | (1 << dst)) << (flavor * n)
        cols = np.flatnonzero(eligible)
        rows = np.searchsorted(states, states[cols] ^ flip_mask)
        value = amplitude * (-1.0) ** (parity[cols] % 2)
        h[rows, cols] += value
        h[cols, rows] += value.conj()

    for cell in range(n_cells):
        a = 2 * cell
        b = a + 1
        left_b = 2 * ((cell - 1) % n_cells) + 1
        # The y period is one, so two unwrapped nearest-neighbor bonds coincide.
        for src, multiplicity, wraps in ((b, 2, False), (left_b, 1, cell == 0)):
            angles = phases if wraps else (0.0, 0.0)
            for flavor in range(4):
                transfer([(flavor, a, src)],
                         -multiplicity * np.exp(0.5j * angles[flavor // 2]))
            pair_1 = [(0, a, src), (1, a, src)]
            pair_2 = [(2, a, src), (3, a, src)]
            transfer(pair_1, -multiplicity * np.exp(1j * angles[0]))
            transfer(pair_2, -multiplicity * np.exp(1j * angles[1]))
            transfer(pair_1 + [(2, src, a), (3, src, a)],
                     -multiplicity * q * np.exp(1j * (angles[0] - angles[1])))
    return np.linalg.eigvalsh(h)


def _free_energies(betas, n_cells, q, phases, hardcore_bosons):
    # Spin exchange in either band preserves the spectrum. Band exchange does
    # too for these two twists, up to complex conjugation for counterflow.
    sectors = Counter()
    for counts in product(range(2 * n_cells + 1), repeat=4):
        band_1, band_2 = sorted((sorted(counts[:2]), sorted(counts[2:])))
        sectors[tuple(band_1 + band_2)] += 1
    spectra = []
    for counts, multiplicity in sectors.items():
        energies = _sector_spectra(counts, n_cells, q, phases, hardcore_bosons)
        spectra.append(np.tile(energies, multiplicity))
    energies = np.concatenate(spectra)
    return np.array([-logsumexp(-beta * energies) / beta for beta in betas])


def strip_curvatures(betas, q, n_cells=2, step=0.001, hardcore_bosons=False):
    """Return extensive coflow and counterflow curvatures along the x boundary."""
    origin = _free_energies(betas, n_cells, q, (0.0, 0.0), hardcore_bosons)
    out = []
    for sign in (+1, -1):
        twisted = _free_energies(betas, n_cells, q, (step, sign * step), hardcore_bosons)
        out.append(2 * (twisted - origin) / step**2)
    return np.array(out).T


if __name__ == "__main__":
    betas = (1.3, 2.0, 4.0)
    for q in (1, 3):
        for beta, (co, counter) in zip(betas, strip_curvatures(betas, q)):
            print(f"2x1 beta={beta} q={q} coflow={co:.7f} counterflow={counter:.7f} "
                  f"relative_drag={(co - counter)/(co + counter):.7f}", flush=True)
    for beta, (co, counter) in zip(betas, strip_curvatures(betas, 3, hardcore_bosons=True)):
        print(f"2x1 hard-core bosons beta={beta} q=3 coflow={co:.7f} counterflow={counter:.7f}")
