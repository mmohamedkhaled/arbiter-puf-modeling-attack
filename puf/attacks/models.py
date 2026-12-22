"""Attackers used in the study.

Both attackers have the same interface, ``fit(C, y)`` and ``predict(C)``, where ``C``
is the raw ``{0, 1}`` challenge matrix. Each one decides whether to use the raw bits
or the public ``phi(C)`` transform.

- :func:`lr_phi` is logistic regression on ``phi(C)``, the attack idea of Rührmair et
  al. (CCS 2010). It uses the L-BFGS solver of scikit-learn with almost no
  regularization (``C=1e6``). It does not try to copy their training setup.
- :func:`lr_raw` is the same classifier on the raw bits. It is a baseline that ignores
  the structure of the PUF.
"""

from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression

from puf.attacks.features import phi_transform


class SklearnAttacker:
    """Gives a scikit-learn classifier the attacker interface.

    Parameters
    ----------
    estimator : scikit-learn classifier
        Any object with ``fit`` and ``predict``. Typed as :data:`typing.Any` because
        scikit-learn does not ship type information.
    use_phi : bool
        If True, apply :func:`phi_transform` to the challenges before fitting
        and predicting; if False, use the raw challenge bits.
    name : str
        Label for the attacker.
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
        # The cast is for mypy only, because ``estimator`` is typed as Any.
        predicted = self.estimator.predict(self._features(challenges))
        return cast("NDArray[np.int64]", predicted)


# These functions return a new attacker each time, so trials never share a model.


def lr_raw() -> SklearnAttacker:
    """Logistic regression on the raw challenge bits (baseline)."""
    return SklearnAttacker(
        LogisticRegression(C=1e6, max_iter=5000, solver="lbfgs"),
        use_phi=False,
        name="LR (raw bits)",
    )


def lr_phi() -> SklearnAttacker:
    """Logistic regression on ``phi(C)`` (the attack studied here)."""
    return SklearnAttacker(
        LogisticRegression(C=1e6, max_iter=5000, solver="lbfgs"),
        use_phi=True,
        name="LR (phi)",
    )
