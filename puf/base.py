"""Shared structural types for the PUF package.

Depends only on numpy and typing, so both ``puf.models`` and ``puf.attacks`` can
import it without creating an import cycle.
"""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class PUF(Protocol):
    """Interface shared by every PUF in this package.

    Any object with a stage count and a batched ``response`` method matches it
    without inheriting from it. This covers :class:`puf.models.arbiter.ArbiterPUF`
    and every wrapper in :mod:`puf.models.obfuscated`.
    """

    @property
    def n_stages(self) -> int:
        """Number of stages, which is also the challenge length."""
        ...

    def response(self, challenges: NDArray[np.int8]) -> NDArray[np.int64]:
        """Return binary responses in {0, 1} for a batch of challenges."""
        ...


class Attacker(Protocol):
    """Interface for a modeling attacker.

    ``fit`` learns from challenges and responses and returns the attacker.
    ``predict`` returns predicted binary responses. The implementation used here is
    :class:`puf.attacks.models.SklearnAttacker`.
    """

    def fit(
        self, challenges: NDArray[np.int8], responses: NDArray[np.int64]
    ) -> "Attacker":
        ...

    def predict(self, challenges: NDArray[np.int8]) -> NDArray[np.int64]:
        ...
