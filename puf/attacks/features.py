"""Public feature transform for the Arbiter PUF.

The delay difference of an Arbiter PUF is linear in the feature vector

    phi_i(C) = prod_{j=i}^{N-1} (1 - 2 c_j)        (suffix product)

but not in the raw challenge bits. The transform is public. Only the weight vector
``theta`` is secret. An attacker who computes ``phi(C)`` therefore faces a linear
classification problem. See Rührmair et al., CCS 2010.

To compute it, map the bits {0, 1} to the signs {+1, -1} with ``w = 1 - 2c`` and take
the cumulative product of ``w`` from right to left along the last axis.
"""

from typing import cast

import numpy as np
from numpy.typing import NDArray


def phi_transform(challenges: NDArray[np.int8]) -> NDArray[np.int64]:
    """Map binary challenges to the feature vector ``phi(C)``.

    Parameters
    ----------
    challenges : numpy.ndarray of int8, shape (..., n_stages)
        Binary challenge bits in {0, 1}.

    Returns
    -------
    numpy.ndarray of integers, same shape as ``challenges``, values in {-1, +1}
        ``phi_i(C) = prod_{j=i}^{N-1} (1 - 2 c_j)``.
    """
    if not np.isin(challenges, (0, 1)).all():
        raise ValueError("challenges must be binary values in {0, 1}")
    w = 1 - 2 * challenges                               # {0,1} -> {+1,-1}
    # Reverse, take the cumulative product, reverse back: phi_i = w_i * ... * w_{N-1}.
    # The cast is for mypy only: np.cumprod is typed as Any. Its result here is an
    # integer array, because numpy widens int8 before multiplying.
    return cast("NDArray[np.int64]", np.cumprod(w[..., ::-1], axis=-1)[..., ::-1])
