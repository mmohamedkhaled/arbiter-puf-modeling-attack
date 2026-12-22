"""Wrappers that change how an Arbiter PUF is seen from the outside.

Three wrappers are simple obfuscations: a secret XOR mask on the challenge, a
secret XOR bit on the response, and a secret permutation of the challenge bits. The
fourth adds response noise, which is not a defense. It is included to show how
unreliable responses affect the attack.

All wrappers have the :class:`puf.base.PUF` interface (``n_stages`` and
``response(challenges)``), so the attack code treats them the same way. They can
also be nested, for example ``NoisyArbiterPUF(InputMaskedPUF(...))``.

What to expect against logistic regression on ``phi(C)``:

- The two XOR masks do not help. They only change signs in ``theta``. See the class
  docstrings and ``tests/test_obfuscation.py``.
- The permutation makes the standard ``phi(C)`` the wrong features, so this attacker
  fails. It says nothing about an attacker who first recovers the permutation.

The measured effect of each wrapper is in ``experiments/obfuscation.ipynb``.
"""

import numpy as np
from numpy.typing import NDArray

from puf.base import PUF


class _ObfuscatedPUF:
    """Base class that holds an inner PUF and forwards ``n_stages`` to it.

    Subclasses override :meth:`response` to change the challenge or the response.
    The inner PUF may itself be a wrapper.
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
    """PUF whose response bits are flipped at random (binary symmetric channel).

    Each response bit is flipped independently with probability ``noise_rate``. New
    noise is drawn on every :meth:`response` call from a seeded generator, so a
    fixed seed gives a repeatable noisy dataset.

    This is a simple noise model. In a real Arbiter PUF, noise is added to the
    delays, so responses with a small delay difference flip more often than others.

    Noise is not a defense. When accuracy is measured against noisy responses with
    ``noise_rate`` below one half, even a perfect model of the noiseless PUF only
    reaches ``1 - noise_rate`` on average.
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

    ``response(C) = inner.response(C XOR mask)``. This does not resist logistic
    regression on ``phi(C)``, because mapping bits to signs turns XOR into a sign
    flip:

        (1 - 2 (c XOR m)) = (1 - 2 c) (1 - 2 m)

    so ``phi_i(C XOR m) = phi_i(C) * s_i`` where ``s_i = prod_{j>=i} (1-2 m_j)``
    is a fixed sign. The masked PUF is therefore a plain Arbiter PUF with weights
    ``theta_i * s_i``. ``tests/test_obfuscation.py`` checks this identity.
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

    ``response(C) = inner.response(C) XOR flip_bit``. This only swaps the two class
    labels, which is the same as changing the sign of ``theta``, so it does not
    resist the attack.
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
    """Connect the challenge bits to the stages in a fixed secret order.

    ``response(C) = inner.response(C[..., perm])``, so bit ``perm[i]`` of the
    challenge drives stage ``i``.

    ``phi_i(C[perm])`` is a product over the bits ``{perm[i], ..., perm[N-1]}``,
    which is usually not a suffix of the original challenge. The response is then
    not linear in the attacker's ``phi(C)``, and logistic regression on it fails.
    The exception is ``phi_0``, the product over all bits, which no permutation can
    change. This is why accuracy stays slightly above one half.

    This is not a robust defense. The permuted PUF is still linear in
    ``phi(C[perm])``, so an attacker who learns ``perm`` is back to the plain PUF.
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
