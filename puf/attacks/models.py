"""Attacker models for the modeling attack.

Each attacker exposes a uniform ``fit(C, y)`` / ``predict(C) -> labels``
interface where ``C`` is the raw ``{0,1}`` challenge matrix. An attacker decides
internally whether to feed the raw bits or the public ``phi(C)`` feature
transform to its underlying estimator.

The canonical attack of Ruehrmair et al. (CCS 2010) is :func:`lr_phi`: logistic
regression on ``phi(C)`` with labels in ``{0,1}`` and negligible regularization.
This is exactly logistic regression on the linear feature space in which the
Arbiter PUF's delay is linear, so it coincides with the Ruehrmair formulation.
:func:`lr_raw` is the naive baseline (ignores the structure). :func:`mlp_phi` is
a flexible baseline that shares the informative feature space.
"""

from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from puf.attacks.features import phi_transform


class SklearnAttacker:
    """Adapter giving a sklearn classifier the raw-challenge attack interface.

    Parameters
    ----------
    estimator : sklearn-compatible classifier
        Any object implementing ``fit`` / ``predict``, typed as :data:`typing.Any`
        because sklearn classifiers are duck-typed rather than sharing a usable ABC.
    use_phi : bool
        If True, apply :func:`phi_transform` to the challenges before fitting
        and predicting; if False, use the raw challenge bits.
    name : str
        Human-readable label used in result tables and plots.
    """

    name: str
    estimator: Any
    use_phi: bool

    def __init__(self, estimator: Any, use_phi: bool, name: str) -> None:
        self.estimator = estimator
        self.use_phi = use_phi
        self.name = name

    def _features(self, C: NDArray[np.int8]) -> NDArray[np.int8] | NDArray[np.int64]:
        return phi_transform(C) if self.use_phi else C

    def fit(
        self, challenges: NDArray[np.int8], responses: NDArray[np.int64]
    ) -> "SklearnAttacker":
        self.estimator.fit(self._features(challenges), responses)
        return self

    def predict(self, challenges: NDArray[np.int8]) -> NDArray[np.int64]:
        # ``estimator`` is duck-typed (Any), so ``predict`` is untyped at the
        # boundary; the cast documents the contract we rely on.
        predicted = self.estimator.predict(self._features(challenges))
        return cast("NDArray[np.int64]", predicted)


# Factories return FRESH attackers so each experimental trial gets a clean model.


def lr_raw() -> SklearnAttacker:
    """Logistic regression on the RAW challenge bits (naive baseline)."""
    return SklearnAttacker(
        LogisticRegression(C=1e6, max_iter=5000, solver="lbfgs"),
        use_phi=False,
        name="LR (raw bits)",
    )


def lr_phi() -> SklearnAttacker:
    """Logistic regression on phi(C) -- the canonical Ruehrmair LR attack."""
    return SklearnAttacker(
        LogisticRegression(C=1e6, max_iter=5000, solver="lbfgs"),
        use_phi=True,
        name="LR (phi)",
    )


def mlp_phi(
    hidden_layer_sizes: tuple[int, ...] = (100,), max_iter: int = 2000
) -> SklearnAttacker:
    """MLP on phi(C) -- a flexible baseline in the informative feature space."""
    return SklearnAttacker(
        MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            max_iter=max_iter,
            random_state=0,
        ),
        use_phi=True,
        name="MLP (phi)",
    )
