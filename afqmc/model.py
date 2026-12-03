from abc import ABC, abstractmethod

import numpy as np


class Model(ABC):
    """A model expressed through local auxiliary-field factors.

    The supported models have a real kinetic half-step T shared by all sectors,
    real local factors and real proposal changes. Each sector contributes one
    determinant. The combined weight including the scalar field weight must
    be nonnegative. Individual sector determinants may have either sign.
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
