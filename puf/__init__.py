"""Arbiter PUF simulation and machine-learning modeling-attack toolkit.

Top-level convenience re-exports so that ``from puf import ArbiterPUF`` keeps
working. The canonical locations are:

- :class:`puf.models.arbiter.ArbiterPUF` -- the PUF model
- :func:`puf.attacks.features.phi_transform` -- the public feature transform
"""

from puf.attacks.features import phi_transform
from puf.models.arbiter import ArbiterPUF

__all__ = ["ArbiterPUF", "phi_transform"]
