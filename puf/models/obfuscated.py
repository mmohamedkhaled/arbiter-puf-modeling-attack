"""Obfuscation wrappers around an Arbiter PUF.

Each wrapper applies a different lightweight "obfuscation" transformation that
has been proposed (informally or in low-cost designs) to frustrate modeling
attacks, while keeping the underlying PUF a plain :class:`ArbiterPUF`. The
wrappers share the :class:`puf.base.PUF` structural interface -- ``n_stages``
and ``response(challenges)`` -- so the attack harness treats them uniformly and
wrappers may be composed (e.g. ``NoisyArbiterPUF(InputMaskedPUF(...))``).

Two of the four (input/output XOR-masking) are *provably* useless against the
canonical LR-``phi`` attack; this is captured algebraically in
``tests/test_obfuscation.py`` and empirically in ``experiments/obfuscation.ipynb``.
Response noise models real-silicon unreliability rather than a defense. Stage
permutation is the subtle case: because ``phi`` is a suffix product, permuting
the challenge bits is *not* absorbed by ``theta``, so it degrades the naive
LR-``phi`` attacker -- see the experiment for the measured effect.
"""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from puf.base import PUF

if TYPE_CHECKING:
    # Imported only for static type hints; no runtime dependency on the concrete
    # class (wrappers accept any PUF, including other wrappers).
    from puf.models.arbiter import ArbiterPUF  # noqa: F401


class _ObfuscatedPUF:
    """Base composition wrapper: forwards the :class:`PUF` interface to an inner PUF.

    Subclasses override :meth:`response` to transform the challenge and/or the
    response. The inner PUF may itself be wrapped, so obfuscations compose.
    """

    inner: PUF

    def __init__(self, inner: PUF) -> None:
        self.inner = inner

    @property
    def n_stages(self) -> int:
        return self.inner.n_stages

    def response(  # pragma: no cover - overridden
        self, challenges: NDArray[np.int8]
    ) -> NDArray[np.int64]:
        raise NotImplementedError


class NoisyArbiterPUF(_ObfuscatedPUF):
    """Arbiter PUF whose response passes through a binary symmetric channel.

    Each response bit is flipped independently with probability ``noise_rate``,
    modelling the unreliable readout of real silicon. Noise is re-sampled on
    every :meth:`response` call from a seeded RNG, so a fixed seed yields a
    reproducible noisy dataset.

    Noise is not a defense -- it degrades *every* attacker (including the
    optimal one) toward ``(1 - noise_rate)`` accuracy, which is the ceiling any
    model of the noisy labels can reach.
    """

    rng: np.random.Generator

    def __init__(
        self, inner: PUF, noise_rate: float = 0.05, seed: int | None = None
    ) -> None:
        super().__init__(inner)
        if not 0.0 <= noise_rate <= 1.0:
            raise ValueError(f"noise_rate must be in [0, 1], got {noise_rate}")
        self.noise_rate = float(noise_rate)
        self.rng = np.random.default_rng(seed)

    def response(self, challenges: NDArray[np.int8]) -> NDArray[np.int64]:
        clean = self.inner.response(challenges)
        flips = self.rng.random(size=clean.shape) < self.noise_rate
        return np.where(flips, 1 - clean, clean).astype(np.int64)


class InputMaskedPUF(_ObfuscatedPUF):
    """XOR the challenge with a fixed secret mask before the PUF.

    ``response(C) = inner.response(C XOR mask)``. This is the classic "hide the
    real challenge" idea. It provides **no resistance** to the canonical LR-``phi``
    attack, because mapping bits to signs turns XOR into a sign flip:

        (1 - 2 (c XOR m)) = (1 - 2 c) (1 - 2 m)

    so ``phi_i(C XOR m) = phi_i(C) * s_i`` where ``s_i = prod_{j>=i} (1-2 m_j)``
    is a fixed sign. The mask is therefore absorbed into ``theta`` (``theta_i
    -> theta_i * s_i``), and a linear classifier on ``phi(C)`` is unaffected.
    This identity is asserted as a unit test in ``tests/test_obfuscation.py``.
    """

    mask: NDArray[np.int8]

    def __init__(
        self, inner: PUF, mask: NDArray[np.int8] | None = None, seed: int | None = None
    ) -> None:
        super().__init__(inner)
        arr: NDArray[np.int8] | NDArray[np.int64]
        if mask is None:
            arr = np.random.default_rng(seed).integers(0, 2, size=inner.n_stages)
        else:
            arr = mask
        self.mask = np.asarray(arr, dtype=np.int8)

    def response(self, challenges: NDArray[np.int8]) -> NDArray[np.int64]:
        return self.inner.response(np.bitwise_xor(challenges, self.mask))


class OutputMaskedPUF(_ObfuscatedPUF):
    """XOR the response with a fixed secret bit.

    ``response(C) = inner.response(C) XOR flip_bit``. This merely relabels the
    two classes ``{0, 1}`` and provides **no resistance**: any classifier learns
    the global label flip from a handful of CRPs.
    """

    flip_bit: int

    def __init__(
        self, inner: PUF, flip_bit: int | None = None, seed: int | None = None
    ) -> None:
        super().__init__(inner)
        if flip_bit is None:
            flip_bit = int(np.random.default_rng(seed).integers(0, 2))
        if flip_bit not in (0, 1):
            raise ValueError(f"flip_bit must be 0 or 1, got {flip_bit}")
        self.flip_bit = int(flip_bit)

    def response(self, challenges: NDArray[np.int8]) -> NDArray[np.int64]:
        return np.bitwise_xor(self.inner.response(challenges), self.flip_bit)


class PermutedStagePUF(_ObfuscatedPUF):
    """Apply a fixed secret permutation to the challenge-to-stage wiring.

    ``response(C) = inner.response(C[..., perm])``: bit ``perm[i]`` of the
    external challenge is routed to physical stage ``i``. This is distinct from
    merely relabelling the delay vector ``theta`` (``theta -> theta[perm]``),
    which the LR-``phi`` attacker absorbs trivially. Here the *suffix-product*
    structure of ``phi`` is reshaped (``phi_i(C[perm])`` is a subset product over
    the index set ``{perm[i], ..., perm[N-1]}``, generally not a suffix), so the
    response is no longer linear in the attacker's ``phi(C)`` features and the
    naive LR-``phi`` attack degrades. The permuted PUF remains linear-additive in
    its own (unknown) feature basis, so it is not a robust defense -- but it is
    the only wrapper here that the naive linear attack cannot simply absorb.
    """

    perm: NDArray[np.int64]

    def __init__(
        self, inner: PUF, perm: NDArray[np.int64] | None = None, seed: int | None = None
    ) -> None:
        super().__init__(inner)
        if perm is None:
            perm = np.random.default_rng(seed).permutation(inner.n_stages)
        perm = np.asarray(perm, dtype=np.int64)
        if sorted(perm.tolist()) != list(range(inner.n_stages)):
            raise ValueError("perm must be a permutation of range(n_stages)")
        self.perm = perm

    def response(self, challenges: NDArray[np.int8]) -> NDArray[np.int64]:
        return self.inner.response(challenges[..., self.perm])
