"""Smoke tests: verify the test harness imports and runs the PUF model.

These are intentionally minimal — they confirm the package is importable and the
basic API behaves. Rigorous correctness checks (phi-transform algebra, pypuf
parity) live in their own test modules added in later milestones.
"""

import numpy as np

from puf import ArbiterPUF


def test_arbiter_puf_is_importable():
    puf = ArbiterPUF(n_stages=8, seed=0)
    assert puf.n_stages == 8
    assert puf.theta.shape == (8,)


def test_response_is_binary():
    puf = ArbiterPUF(n_stages=16, seed=1)
    rng = np.random.default_rng(123)
    challenges = rng.integers(0, 2, size=(50, 16), dtype=np.int8)
    responses = puf.response(challenges)
    assert responses.shape == (50,)
    assert set(np.unique(responses)).issubset({0, 1})


def test_response_is_deterministic_under_fixed_seed():
    puf_a = ArbiterPUF(n_stages=32, seed=42)
    puf_b = ArbiterPUF(n_stages=32, seed=42)
    rng = np.random.default_rng(7)
    challenges = rng.integers(0, 2, size=(20, 32), dtype=np.int8)
    np.testing.assert_array_equal(
        puf_a.response(challenges), puf_b.response(challenges)
    )


def test_delay_matches_response_sign():
    puf = ArbiterPUF(n_stages=24, seed=3)
    rng = np.random.default_rng(99)
    challenges = rng.integers(0, 2, size=(30, 24), dtype=np.int8)
    delay = puf.delay(challenges)
    responses = puf.response(challenges)
    np.testing.assert_array_equal((delay > 0).astype(np.int64), responses)
