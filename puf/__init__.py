"""Arbiter PUF simulation and machine learning modeling attack.

The two main names can be imported directly from ``puf``. They are defined in:

- :class:`puf.models.arbiter.ArbiterPUF`: the PUF model
- :func:`puf.attacks.features.phi_transform`: the public feature transform
"""

from puf.attacks.features import phi_transform
from puf.models.arbiter import ArbiterPUF

__all__ = ["ArbiterPUF", "phi_transform"]
