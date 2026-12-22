"""Comparison with pypuf, an independent PUF simulator.

pypuf (Wisiol et al., DOI 10.5281/zenodo.3901410) is compared with this package in two
steps:

- ``test_phi_matches_pypuf_arbiter_transform`` compares ``phi_transform`` with the
  challenge transform that pypuf uses for its own Arbiter PUF.
- ``test_pypuf_ltf_eval_matches_our_delay`` compares ``theta . phi(C)`` with pypuf when
  both use the same ``theta`` and the same ``phi(C)``.

The delays are compared instead of the response bits, because the two packages use
different signs for the responses.

pypuf is installed with ``--no-deps`` (see requirements-dev.txt). These tests are
skipped when it is missing.
"""

import numpy as np
import pytest

pytest.importorskip("pypuf")
from pypuf.simulation.delay import ArbiterPUF as PypufArbiterPUF  # noqa: E402
from pypuf.simulation.delay import LTFArray  # noqa: E402

from puf import ArbiterPUF, phi_transform  # noqa: E402


def test_phi_matches_pypuf_arbiter_transform():
    C = np.random.default_rng(0).integers(0, 2, size=(200, 64), dtype=np.int8)
    # pypuf takes challenges in {+1, -1} and returns shape (challenges, chains, stages).
    pypuf_phi = PypufArbiterPUF.transform_atf(1 - 2 * C, k=1)[:, 0, :]
    np.testing.assert_array_equal(phi_transform(C), pypuf_phi)


def test_pypuf_ltf_eval_matches_our_delay():
    n_stages = 64
    puf = ArbiterPUF(n_stages=n_stages, seed=42)
    C = np.random.default_rng(0).integers(0, 2, size=(200, n_stages), dtype=np.int8)
    phi = phi_transform(C)
    our_delay = puf.delay(C)

    # transform="id" makes pypuf use the features exactly as given.
    arr = LTFArray(
        weight_array=puf.theta.reshape(1, n_stages),
        transform="id",
        combiner="xor",
    )
    sub_challenges = phi.reshape(phi.shape[0], 1, n_stages)
    pypuf_delay = arr.ltf_eval(sub_challenges).ravel()

    np.testing.assert_allclose(our_delay, pypuf_delay, rtol=0, atol=1e-9)
