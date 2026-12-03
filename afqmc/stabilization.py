import numpy as np
from scipy.linalg import qr


def green_from_blocks(blocks):
    """Compute (I + B_last ... B_first)^-1 with column-pivoted QR."""
    n = len(blocks[0])
    q = right = np.eye(n)
    scales = np.ones(n)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        for block in blocks:
            q, r, piv = qr((block @ q) * scales, pivoting=True)
            scales = np.abs(r.diagonal())
            if np.any(scales == 0):
                raise np.linalg.LinAlgError("Singular imaginary-time product in pivoted QR")
            # The product so far is Q diag(scales) right.
            right = (r / scales[:, None]) @ right[piv]

        # Left-scale I + Q D right so neither term contains large D entries.
        lhs_identity = q.conj().T / np.maximum(scales, 1.)[:, None]
        lhs = lhs_identity + np.minimum(scales, 1.)[:, None] * right
        green = np.linalg.solve(lhs, lhs_identity)
        if not np.isfinite(green).all():
            raise FloatingPointError("Nonfinite rebuilt Green matrix")
        return green
