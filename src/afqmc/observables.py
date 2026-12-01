import numpy as np


def hubbard_observables(G_up, G_down, sublattice_signs):
    """Measure density, double occupancy, and equal-time spin correlations."""
    identity = np.eye(len(G_up))
    rho_up = identity - G_up.T
    rho_down = identity - G_down.T
    n_up, n_down = np.diag(rho_up), np.diag(rho_down)
    polarization = n_up - n_down
    spin_correlation = 0.25 * (
        np.outer(polarization, polarization) - rho_up * rho_up.T
        - rho_down * rho_down.T + np.diag(n_up + n_down)
    )
    return {
        "density": np.mean(n_up + n_down),
        "double_occupancy": np.mean(n_up * n_down),
        "spin_correlation": spin_correlation,
        "spin_structure_factor": sublattice_signs @ spin_correlation @ sublattice_signs / len(G_up),
    }
