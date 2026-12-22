"""Tests for the ArbiterPUF model.

``test_delay_matches_simulated_race`` is the independent check: it simulates the race
between the two signals and compares the result with the linear model. The other tests
check that the parts of the class agree with each other.
"""

import numpy as np

from puf import ArbiterPUF
from puf.attacks.features import phi_transform


def test_delay_matches_simulated_race():
    # Each stage has four delays: straight top, straight bottom, cross to top and
    # cross to bottom. The simulation below does not use phi or theta.
    n = 16
    rng = np.random.default_rng(0)
    delays = rng.normal(10.0, 1.0, size=(n, 4))
    C = rng.integers(0, 2, size=(200, n), dtype=np.int8)

    raced = np.empty(len(C))
    for row, challenge in enumerate(C):
        top = bottom = 0.0
        for bit, (top_top, bottom_bottom, to_top, to_bottom) in zip(
            challenge, delays, strict=True
        ):
            if bit == 0:
                top, bottom = top + top_top, bottom + bottom_bottom
            else:
                top, bottom = bottom + to_top, top + to_bottom
        raced[row] = top - bottom

    # Formulas from the docstring of puf/models/arbiter.py.
    a = delays[:, 0] - delays[:, 1]
    b = delays[:, 2] - delays[:, 3]
    puf = ArbiterPUF(n_stages=n, seed=0)
    puf.theta = (a - b) / 2
    puf.theta[1:] += (a[:-1] + b[:-1]) / 2
    constant = (a[-1] + b[-1]) / 2  # ArbiterPUF leaves this term out

    np.testing.assert_allclose(puf.delay(C) + constant, raced, rtol=0, atol=1e-9)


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
