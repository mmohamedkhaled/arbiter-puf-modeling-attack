"""Correctness of the ArbiterPUF model: delay == theta . phi, response == sign.

These tests check the linear additive-delay model against explicit, independent
computations (brute-force dot products and sign rules). They do not rely on the
``encode``/``phi_transform`` shortcut beyond verifying internal consistency.
"""

import numpy as np

from puf import ArbiterPUF
from puf.attacks.features import phi_transform


def test_delay_equals_theta_dot_phi():
    puf = ArbiterPUF(n_stages=32, seed=7)
    C = np.random.default_rng(11).integers(0, 2, size=(50, 32), dtype=np.int8)
    np.testing.assert_allclose(puf.delay(C), phi_transform(C) @ puf.theta)


def test_response_is_sign_of_delay():
    puf = ArbiterPUF(n_stages=24, seed=3)
    C = np.random.default_rng(5).integers(0, 2, size=(60, 24), dtype=np.int8)
    np.testing.assert_array_equal(puf.response(C), (puf.delay(C) > 0).astype(np.int64))


def test_delay_is_linear_in_theta():
    # Delta(C) = theta . phi(C) must scale linearly with theta.
    puf = ArbiterPUF(n_stages=16, seed=9)
    C = np.random.default_rng(2).integers(0, 2, size=(20, 16), dtype=np.int8)
    np.testing.assert_allclose(3.5 * puf.delay(C), phi_transform(C) @ (3.5 * puf.theta))


def test_theta_is_fixed_by_seed():
    a = ArbiterPUF(n_stages=8, seed=123)
    b = ArbiterPUF(n_stages=8, seed=123)
    np.testing.assert_array_equal(a.theta, b.theta)


def test_response_bitset_is_binary():
    puf = ArbiterPUF(n_stages=64, seed=42)
    C = np.random.default_rng(0).integers(0, 2, size=(200, 64), dtype=np.int8)
    assert set(np.unique(puf.response(C))).issubset({0, 1})
