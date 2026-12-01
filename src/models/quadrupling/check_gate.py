"""Verify the correlated hopping field sum on the two-site fermionic Fock space."""

import numpy as np
from scipy import sparse


def creation(orbital):
    states = np.arange(256)
    empty = states[(states & (1 << orbital)) == 0]
    filled = empty | (1 << orbital)
    lower_orbitals = (1 << orbital) - 1
    phase = [(-1) ** (int(state) & lower_orbitals).bit_count() for state in empty]
    return sparse.csr_matrix((phase, (filled, empty)), shape=(256, 256))


def gate_error(dt, d=1.0, q=3.0):
    # Orbital order is (1i, 1j, 2i, 2j), each with spin up then down.
    create = [creation(k) for k in range(8)]
    pair = [create[k] @ create[k + 1] for k in (0, 2, 4, 6)]
    left = pair[0] @ pair[1].T
    right = pair[3] @ pair[2].T
    exchange = pair[0] @ pair[3] @ pair[2].T @ pair[1].T
    generator = dt * (d * (left + right) + q * exchange)
    identity = sparse.eye(256, format="csr")
    # The cube of this directed generator vanishes.
    exact = identity + generator + 0.5 * (generator @ generator)

    hop1 = [create[k] @ create[k + 2].T for k in (0, 1)]
    hop2 = [create[k] @ create[k - 2].T for k in (6, 7)]
    h = dt * d
    k = dt * q + h**2
    active_probability = h**2 / k
    amplitude = np.sqrt(k / h)
    field_sum = (1 - active_probability) * identity
    for sign1 in (-1, 1):
        for sign2 in (-1, 1):
            gate = identity
            for spin in (0, 1):
                gate = gate @ (identity + sign1 * amplitude * hop1[spin])
                gate = gate @ (identity + sign2 * amplitude * hop2[spin])
            field_sum = field_sum + active_probability * gate / 4
    return abs(field_sum - exact).max()


if __name__ == "__main__":
    for dt in (0.025, 0.1, 0.2):
        error = gate_error(dt)
        print(f"dt={dt:g}  maximum matrix-element error={error:.3e}")
        assert error < 1e-14
