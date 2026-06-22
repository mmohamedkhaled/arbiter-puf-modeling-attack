"""Mathematical model of an N-stage Arbiter Physical Unclonable Function (PUF).

The Arbiter PUF routes a signal through two parallel delay paths of N stages.
Each stage swaps or keeps the two paths depending on the challenge bit. The
total delay difference between the top and bottom path is a *linear* additive
function of per-stage delay parameters (manufacturing variation). An arbiter
latches which path arrived first and outputs the response bit.

Linear additive-delay model
---------------------------
Let ``theta_i`` be the (secret) delay difference introduced at stage ``i`` and
``C = (c_0, ..., c_{N-1})`` be a binary challenge. Define the parity-like
feature

    phi_i(C) = prod_{j=i}^{N-1} (1 - 2 * c_j)         (suffix product)

Then the total delay difference is the inner product

    Delta(C) = sum_i theta_i * phi_i(C)

and the response is ``r(C) = 1 if Delta(C) > 0 else 0``.

Because ``Delta(C)`` is *linear* in the feature vector ``phi(C)`` (computed by
:func:`puf.attacks.features.phi_transform`), a linear classifier that is handed
``phi(C)`` can reproduce the PUF almost exactly given enough challenge-response
pairs. This is the canonical modeling attack of Rührmair et al. (CCS 2010).
"""

import numpy as np
from numpy.typing import NDArray

from puf.attacks.features import phi_transform


class ArbiterPUF:
    """Noiseless N-stage Arbiter PUF with additive linear delay.

    Parameters
    ----------
    n_stages : int, default 64
        Number of delay stages (and the length of each challenge).
    seed : int or None
        Seed for the secret per-stage delay vector ``theta``. Fixed for
        reproducibility; ``None`` draws a fresh instance.

    Notes
    -----
    Structurally satisfies :class:`puf.base.PUF` (exposes ``n_stages`` and a
    batched ``response``), so it can be passed anywhere a ``PUF`` is expected,
    including as the ``inner`` of an obfuscation wrapper.
    """

    n_stages: int
    theta: NDArray[np.float64]
    rng: np.random.Generator

    def __init__(self, n_stages: int = 64, seed: int | None = None) -> None:
        self.n_stages = n_stages
        self.rng = np.random.default_rng(seed)
        # Secret per-stage delay differences modelling manufacturing variation.
        self.theta = self.rng.standard_normal(n_stages)

    def encode(self, challenges: NDArray[np.int8]) -> NDArray[np.int64]:
        """Map challenges to the linear feature vector ``phi(C)``.

        Thin wrapper over :func:`puf.attacks.features.phi_transform` so that
        model code and attack code share a single source of truth for the
        transform. Returns ``phi_i(C) = prod_{j>=i} (1 - 2 c_j)`` in {-1, +1}.
        """
        return phi_transform(challenges)

    def delay(self, challenges: NDArray[np.int8]) -> NDArray[np.float64]:
        """Total top-vs-bottom delay difference ``Delta(C) = theta . phi(C)``."""
        return self.encode(challenges) @ self.theta

    def response(self, challenges: NDArray[np.int8]) -> NDArray[np.int64]:
        """Binary response ``1 if Delta(C) > 0 else 0`` (batched, noiseless)."""
        return (self.delay(challenges) > 0).astype(np.int64)
