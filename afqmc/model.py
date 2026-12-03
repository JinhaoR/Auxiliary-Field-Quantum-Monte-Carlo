from abc import ABC, abstractmethod

import numpy as np


class Model(ABC):
    """A model expressed through local auxiliary-field factors.

    T is the kinetic half-step, shared by all sectors.
    Each sector contributes one fermion determinant.
    """

    T: np.ndarray
    sectors: tuple

    @abstractmethod
    def initial_field(self, M, rng):
        """Return X with shape (M, number_of_fields)."""
        ...

    @abstractmethod
    def factor(self, field, x, sector):
        """Return (a, b, v) for D = I + v E_ab.

        Return None when this factor is the identity.
        """
        ...

    @abstractmethod
    def propose(self, field, x, rng):
        """Return new_x, changes, and field_ratio.

        changes[sector] = (a, b, delta) represents
        D_new @ inverse(D_old) = I + delta E_ab.

        field_ratio includes the scalar field-weight ratio
        and any reverse/forward proposal correction.
        """
        ...