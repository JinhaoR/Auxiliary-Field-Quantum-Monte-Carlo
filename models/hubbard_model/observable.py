
import numpy as np

def hubbard_observables(G, eta):
    G_up = G[+1]
    G_down = G[-1]

    N = G_up.shape[0]
    identity = np.eye(N)

    rho_up = identity - G_up.T
    rho_down = identity - G_down.T

    n_up = np.diag(rho_up)
    n_down = np.diag(rho_down)
    m = n_up - n_down

    density = np.mean(n_up + n_down)
    double_occupancy = np.mean(n_up * n_down)

    spin_correlation = 0.25 * (
        np.outer(m, m)
        - rho_up * rho_up.T
        - rho_down * rho_down.T
        + np.diag(n_up + n_down)
    )

    S_AF = eta @ spin_correlation @ eta / N

    return {
        "density": density,
        "double_occupancy": double_occupancy,
        "spin_correlation": spin_correlation,
        "S_AF": S_AF,
    }
