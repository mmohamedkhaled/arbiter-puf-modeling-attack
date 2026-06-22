"""Public feature transform for the Arbiter PUF.

The Arbiter PUF's top-vs-bottom delay difference is a *linear* function of the
parity-like feature vector

    phi_i(C) = prod_{j=i}^{N-1} (1 - 2 c_j)        (suffix product)

but highly non-linear in the raw challenge bits. This transform is public
knowledge (only the secret per-stage delay vector `theta` is hidden), so an
attacker who computes `phi(C)` reduces the PUF to a linearly separable problem.
Handing `phi(C)` to a linear classifier collapses the PUF; handing the raw bits
does not. See Rührmair et al., CCS 2010.

Computation
-----------
Map bits {0,1} -> signs {+1,-1} via `w = 1 - 2c`, then take the right-to-left
cumulative product of `w` along the last axis, so that `phi_i` is the suffix
product `w_i * w_{i+1} * ... * w_{N-1}`. Vectorised over arbitrary leading batch
dimensions.
"""

from typing import cast

import numpy as np
from numpy.typing import NDArray


def phi_transform(challenges: NDArray[np.int8]) -> NDArray[np.int64]:
    """Map binary challenges to the linear feature vector ``phi(C)``.

    Parameters
    ----------
    challenges : numpy.ndarray of int8, shape (..., n_stages)
        Binary challenge bits in {0, 1}.

    Returns
    -------
    numpy.ndarray of int64, same shape as ``challenges``, values in {-1, +1}
        ``phi_i(C) = prod_{j=i}^{N-1} (1 - 2 c_j)``, the suffix product of the
        ``{+1,-1}``-mapped bits.
    """
    if not np.isin(challenges, (0, 1)).all():
        raise ValueError("challenges must be binary values in {0, 1}")
    w = 1 - 2 * challenges                               # {0,1} -> {+1,-1}
    # Reverse, cumprod along the last axis, reverse back: phi_i = w_i*...*w_{N-1}.
    # np.cumprod is typed as Any; the suffix product of {0,1} bits is deterministically
    # int64 (numpy widens the integer accumulator), so the cast is sound.
    return cast("NDArray[np.int64]", np.cumprod(w[..., ::-1], axis=-1)[..., ::-1])
