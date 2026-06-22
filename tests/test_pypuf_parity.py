"""Cross-implementation parity against pypuf's ``LTFArray``.

pypuf (Wisiol et al., DOI 10.5281/zenodo.3901410) is the reference simulator
for PUF modeling attacks. We cross-check our core linear algebra
``delay(C) = theta . phi(C)`` against pypuf's ``LTFArray.ltf_eval`` evaluated on
the SAME ``theta`` and the SAME ``phi(C)`` that we compute.

Comparing raw real-valued linear combinations (rather than ``{0,1}`` response
bits) avoids the arbitrary response-sign convention, which differs between
implementations and is not a correctness property.

Note
----
This test validates the **linear algebra** (``theta . phi``) against pypuf.
The ``phi``-transform **convention** itself (suffix-product indexing and sign)
is validated against a brute-force reference in ``tests/test_phi.py``; pypuf's
own Arbiter ``shift`` transform is unavailable in the ``--no-deps`` install
(only ``transform='id'``), so we do not cross-check ``phi`` feature-by-feature
against pypuf and instead feed pypuf our precomputed ``phi(C)``.

pypuf's own MLP attacker requires ``tensorflow~=2.4.0``, which is unavailable on
Python 3.12 and is not used here. This test uses only the dependency-free
``LTFArray`` simulator and is skipped automatically (``pytest.importorskip``)
when pypuf is not installed.
"""

import numpy as np
import pytest

pytest.importorskip("pypuf")
from pypuf.simulation.delay import LTFArray  # noqa: E402

from puf import ArbiterPUF, phi_transform  # noqa: E402


def test_pypuf_ltf_eval_matches_our_delay():
    n_stages = 64
    puf = ArbiterPUF(n_stages=n_stages, seed=42)
    C = np.random.default_rng(0).integers(0, 2, size=(200, n_stages), dtype=np.int8)
    phi = phi_transform(C)
    our_delay = puf.delay(C)

    # Pass theta WITHOUT a manual bias: pypuf appends its own bias slot so that
    # arr.n == n_stages, matching the length of our phi. transform='id' means
    # pypuf consumes the features as-is (no suffix-product transform) -- exactly
    # what we want, since we feed it our precomputed phi(C).
    arr = LTFArray(
        weight_array=puf.theta.reshape(1, n_stages),
        transform="id",
        combiner="xor",
    )
    sub_challenges = phi.reshape(phi.shape[0], 1, n_stages)
    pypuf_delay = arr.ltf_eval(sub_challenges).ravel()

    np.testing.assert_allclose(our_delay, pypuf_delay, atol=1e-9)
