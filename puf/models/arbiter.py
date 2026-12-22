"""Mathematical model of an Arbiter Physical Unclonable Function (PUF) with N stages.

A signal races through two parallel paths of N stages. In each stage the challenge
bit decides whether the two paths go straight or cross. An arbiter at the end
outputs one bit that says which path was faster.

Linear delay model
------------------
For a binary challenge ``C = (c_0, ..., c_{N-1})`` define the feature

    phi_i(C) = prod_{j=i}^{N-1} (1 - 2 * c_j)         (suffix product)

This class computes the delay difference and the response as

    Delta(C) = sum_i theta_i * phi_i(C)
    r(C)     = 1 if Delta(C) > 0 else 0

where ``theta`` is the secret weight vector.

How this relates to a real delay line
-------------------------------------
Let ``a_i`` and ``b_i`` be the delay differences (top minus bottom) that stage ``i``
adds when its paths go straight and when they cross. Following the race stage by
stage gives

    theta_0  = (a_0 - b_0) / 2
    theta_i  = (a_i - b_i) / 2 + (a_{i-1} + b_{i-1}) / 2       for i > 0
    constant = (a_{N-1} + b_{N-1}) / 2

So ``theta_i`` mixes two neighbouring stages, and the exact model also has a
constant term. ``tests/test_model.py`` checks these formulas against a simulated
race. As a simplification, this class leaves the constant term out and draws every
``theta_i`` from the same standard normal distribution.

``Delta(C)`` is linear in ``phi(C)``, so a linear classifier that is given
``phi(C)`` can learn to predict the PUF from enough challenge response pairs. This
is the idea behind the logistic regression attack of Rührmair et al. (CCS 2010).
"""

import numpy as np
from numpy.typing import NDArray

from puf.attacks.features import phi_transform


class ArbiterPUF:
    """Noiseless Arbiter PUF with the linear delay model described above.

    Parameters
    ----------
    n_stages : int, default 64
        Number of delay stages, which is also the length of each challenge.
    seed : int or None
        Seed for the secret weight vector ``theta``. ``None`` draws a different PUF
        each time.

    Notes
    -----
    Matches the :class:`puf.base.PUF` interface, so it can be used anywhere a
    ``PUF`` is expected, including as the ``inner`` PUF of a wrapper.
    """

    n_stages: int
    theta: NDArray[np.float64]
    rng: np.random.Generator

    def __init__(self, n_stages: int = 64, seed: int | None = None) -> None:
        self.n_stages = n_stages
        self.rng = np.random.default_rng(seed)
        # Secret weights that stand for manufacturing variation.
        self.theta = self.rng.standard_normal(n_stages)

    def encode(self, challenges: NDArray[np.int8]) -> NDArray[np.int64]:
        """Map challenges to the feature vector ``phi(C)`` with values in {-1, +1}.

        Calls :func:`puf.attacks.features.phi_transform`, so the model and the
        attack use the same definition of the transform.
        """
        return phi_transform(challenges)

    def delay(self, challenges: NDArray[np.int8]) -> NDArray[np.float64]:
        """Delay difference ``Delta(C) = theta . phi(C)`` for a batch of challenges."""
        return self.encode(challenges) @ self.theta

    def response(self, challenges: NDArray[np.int8]) -> NDArray[np.int64]:
        """Noiseless response, ``1 if Delta(C) > 0 else 0``, for a batch."""
        return (self.delay(challenges) > 0).astype(np.int64)
