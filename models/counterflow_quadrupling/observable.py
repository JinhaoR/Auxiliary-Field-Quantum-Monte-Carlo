import numpy as np


def counterflow_observables(G):
    """Measure density, pairs, and counterflow from the sector Green matrices.

    Component arrays use the order (1, 2). With p_i = c_down c_up,
    pair_correlation[alpha - 1, i, j] measures <p_i,alpha^dagger p_j,alpha>.
    counterflow_correlation[i, j] measures <Phi_i Phi_j^dagger>, where
    Phi_i = p_i,1^dagger p_i,2. Structure factors are sum_ij C_ij / N.
    """
    N = G[(1, +1)].shape[0]
    identity = np.eye(N)
    density = []
    double_occupancy = []
    pair_correlation = []
    hole_pair_correlation = []

    for alpha in (1, 2):
        G_up = G[(alpha, +1)]
        G_down = G[(alpha, -1)]
        rho_up = identity - G_up.T
        rho_down = identity - G_down.T
        n_up = rho_up.diagonal()
        n_down = rho_down.diagonal()

        density.append((n_up + n_down).mean())
        double_occupancy.append((n_up * n_down).mean())
        pair_correlation.append(rho_up * rho_down)
        hole_pair_correlation.append(G_up * G_down)

    pair_correlation = np.asarray(pair_correlation)
    # Multiply within each sample, before averaging over the auxiliary fields.
    # Using hole pairs also gives the correct on-site entry (i == j).
    counterflow_correlation = pair_correlation[0] * hole_pair_correlation[1]

    return {
        "density": np.asarray(density),
        "double_occupancy": np.asarray(double_occupancy),
        "pair_correlation": pair_correlation,
        "counterflow_correlation": counterflow_correlation,
        "S_pair": pair_correlation.sum(axis=(1, 2)) / N,
        "S_counterflow": counterflow_correlation.sum() / N,
    }