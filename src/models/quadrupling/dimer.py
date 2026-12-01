"""Exact grand-canonical benchmarks on one bond and one periodic honeycomb cell."""

import numpy as np


def _add_transfer(matrix, operators, amplitude, hermitian=True):
    """Add an operator string and optionally its adjoint in the eight-mode basis."""
    for column in range(256):
        state = column
        sign = 1
        for mode, create in reversed(operators):
            mask = 1 << mode
            if bool(state & mask) == create:
                break
            if (state & (mask - 1)).bit_count() % 2:
                sign = -sign
            state ^= mask
        else:
            matrix[state, column] += amplitude * sign
            if hermitian:
                matrix[column, state] += amplitude.conjugate() * sign


def _two_site_terms(t, U, mu, d, q, phases=None):
    # Mode order within each site: (1 up, 1 down, 2 up, 2 down).
    states = np.arange(256)
    occupations = (states[:, None] >> np.arange(8)) & 1
    component_counts = occupations.reshape(256, 2, 2, 2).sum(axis=(1, 3))
    pairs = (occupations[:, ::2] * occupations[:, 1::2]).sum(axis=1)
    # A periodic one-cell honeycomb torus has three parallel A-B links.
    # Only the link from B(x-1,y) to A(x,y) crosses the chosen x boundary.
    def link_sum(angle):
        return 1.0 if phases is None else 2.0 + np.exp(1j * angle)

    phase_1, phase_2 = (0.0, 0.0) if phases is None else phases
    kinetic, pair, exchange = np.zeros((3, 256, 256), dtype=float if phases is None else complex)
    for mode in range(4):
        angle = (phase_1, phase_2)[mode // 2] / 2
        _add_transfer(kinetic, [(mode, True), (4 + mode, False)], -t * link_sum(angle))
    for up, angle in ((0, phase_1), (2, phase_2)):
        _add_transfer(pair, [(up, True), (up + 1, True),
                             (up + 5, False), (up + 4, False)], -d * link_sum(angle))
    _add_transfer(exchange, [(0, True), (1, True), (6, True), (7, True),
                             (3, False), (2, False), (5, False), (4, False)],
                  -q * link_sum(phase_1 - phase_2))

    h = kinetic + pair + exchange + np.diag(U * pairs - mu * occupations.sum(axis=1))
    return h, component_counts, pairs, pair, exchange


def dimer_exact(beta, t=1.0, U=-6.0, mu=-3.1, d=1.0, q=3.0):
    """Return thermal densities per site and the extensive energies of one open bond."""
    h, component_counts, pairs, pair, exchange = _two_site_terms(t, U, mu, d, q)
    energies, vectors = np.linalg.eigh(h)
    weights = np.exp(-beta * (energies - energies[0]))
    weights /= weights.sum()
    density_matrix = (vectors * weights) @ vectors.T
    probabilities = density_matrix.diagonal()
    density = probabilities @ component_counts / 2
    return {
        "density_1": density[0],
        "density_2": density[1],
        "energy": weights @ energies,
        "minus_H_U": -U * (probabilities @ pairs),
        "minus_H_d": -np.sum(density_matrix * pair),
        "minus_H_q": -np.sum(density_matrix * exchange),
    }


def one_cell_correlations(beta, q=3.0):
    """Density per flavour, pair transfer and pair counter-transfer on a neighbour."""
    h, counts, _, pair, _ = _two_site_terms(1.0, -6.0, -3.1, 1.0, q, (0.0, 0.0))
    _, _, _, _, exchange = _two_site_terms(1.0, -6.0, -3.1, 1.0, 1.0, (0.0, 0.0))
    energies, vectors = np.linalg.eigh(h)
    weights = np.exp(-beta * (energies - energies[0]))
    density_matrix = (vectors * (weights / weights.sum())) @ vectors.conj().T
    density = density_matrix.diagonal().real @ counts.sum(axis=1) / 8
    # Three parallel bonds, two directions and (for the pair transfer) two bands.
    pair_nn = -np.vdot(density_matrix, pair).real / 12
    quartet_nn = -np.vdot(density_matrix, exchange).real / 6
    return density, pair_nn, quartet_nn


def one_cell_curvatures(beta, q=3.0, step=0.001, partition_ratio=False):
    """Twist curvature or the finite-angle partition-ratio observable used in AFQMC."""
    def free_energy(theta_1, theta_2):
        h, *_ = _two_site_terms(1.0, -6.0, -3.1, 1.0, q, (theta_1, theta_2))
        energies = np.linalg.eigvalsh(h)
        return energies[0] - np.log(np.exp(-beta * (energies - energies[0])).sum()) / beta

    origin = free_energy(0.0, 0.0)
    # F(-θ) = F(θ) by complex conjugation.
    shifts = np.array([free_energy(step, sign * step) - origin for sign in (+1, -1)])
    if partition_ratio:
        return tuple(-2 * np.expm1(-beta * shifts) / (beta * step**2))
    return tuple(2 * shifts / step**2)


def one_cell_trotter_response(beta, slices, q=3.0, twist=0.1):
    """Fock-space trace of the ordered AFQMC gates, with no field sampling."""
    from scipy.linalg import expm

    dt = beta / slices
    states = np.arange(256)
    occupations = (states[:, None] >> np.arange(8)) & 1
    doubles = (occupations[:, ::2] * occupations[:, 1::2]).sum(axis=1)
    transfer_1, transfer_2 = np.zeros((2, 256, 256))
    _add_transfer(transfer_1, [(0, True), (1, True), (5, False), (4, False)],
                  1.0, hermitian=False)
    _add_transfer(transfer_2, [(6, True), (7, True), (3, False), (2, False)],
                  1.0, hermitian=False)
    exchange = transfer_1 @ transfer_2

    def trace(phases):
        kinetic = np.diag((3.1 * occupations.sum(axis=1)).astype(complex))
        for mode in range(4):
            amp = -(2 + np.exp(0.5j * phases[mode // 2]))
            _add_transfer(kinetic, [(mode, True), (4 + mode, False)], amp)
        step = np.exp(6 * dt * doubles)[:, None] * expm(-dt * kinetic)
        for bond in range(3):
            a, b = phases if bond == 1 else (0.0, 0.0)
            forward = (
                np.eye(256) + dt * (np.exp(1j*a) * transfer_1 + np.exp(-1j*b) * transfer_2)
                + (dt*q + dt**2) * np.exp(1j*(a-b)) * exchange
            )
            step = forward.conj().T @ (forward @ step)
        return np.trace(np.linalg.matrix_power(step, slices)).real

    origin = trace((0.0, 0.0))
    return tuple(2 * (1 - trace((twist, sign * twist)) / origin) / (beta * twist**2)
                 for sign in (+1, -1))


if __name__ == "__main__":
    for beta in (1.3, 2.0, 4.0):
        print(f"beta={beta}", {key: round(value.item(), 9)
                               for key, value in dimer_exact(beta).items()})
    for q in (0, 3):
        for beta in (0.5, 1.3, 2.0, 4.0):
            coflow, counterflow = one_cell_curvatures(beta, q)
            print(f"periodic one-cell beta={beta} q={q} "
                  f"coflow={coflow:.7f} counterflow={counterflow:.7f}")
