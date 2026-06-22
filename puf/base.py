"""Shared structural types for the PUF package.

Kept dependency-free (numpy + typing only) so both ``puf.models`` and
``puf.attacks`` can import it without creating a runtime import cycle.
"""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class PUF(Protocol):
    """Structural interface satisfied by every attackable PUF in this package.

    Any object exposing a stage count and a batched binary ``response`` method --
    :class:`puf.models.arbiter.ArbiterPUF` and every obfuscation wrapper --
    satisfies this protocol structurally; no explicit inheritance is required.
    """

    n_stages: int

    def response(self, challenges: NDArray[np.int8]) -> NDArray[np.int64]:
        """Return binary responses in {0, 1} for a batch of challenges."""
        ...


class Attacker(Protocol):
    """Structural interface for a modeling attacker.

    Any object with ``fit`` (consumes CRPs, returns self) and ``predict``
    (returns predicted binary labels) satisfies this protocol -- notably
    :class:`puf.attacks.models.SklearnAttacker`.
    """

    def fit(
        self, challenges: NDArray[np.int8], responses: NDArray[np.int64]
    ) -> "Attacker":
        ...

    def predict(self, challenges: NDArray[np.int8]) -> NDArray[np.int64]:
        ...
