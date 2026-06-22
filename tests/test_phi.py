"""Correctness of the public feature transform ``phi(C)``.

Validates :func:`puf.attacks.features.phi_transform` against a brute-force
suffix product and against its defining algebraic properties. These tests pin
down the indexing and sign convention independently of any external tool.
"""

import numpy as np

from puf.attacks.features import phi_transform


def brute_force_phi(C):
    """Reference suffix product via explicit Python loops over (row, i, j)."""
    C = np.asarray(C)
    m, N = C.shape
    phi = np.empty((m, N), dtype=float)
    for row in range(m):
        for i in range(N):
            prod = 1.0
            for j in range(i, N):
                prod *= 1 - 2 * C[row, j]
            phi[row, i] = prod
    return phi


def test_phi_matches_brute_force_suffix_product():
    rng = np.random.default_rng(0)
    C = rng.integers(0, 2, size=(40, 16), dtype=np.int8)
    np.testing.assert_allclose(phi_transform(C), brute_force_phi(C))


def test_phi_values_are_pm1():
    rng = np.random.default_rng(1)
    phi = phi_transform(rng.integers(0, 2, size=(100, 64), dtype=np.int8))
    assert set(np.unique(phi)).issubset({-1, 1})


def test_phi_suffix_recursion():
    # Defining relation: phi_i = w_i * phi_{i+1}, with phi_{N-1} = w_{N-1}.
    C = np.array([[1, 0, 1, 1, 0, 1]], dtype=np.int8)
    w = 1 - 2 * C
    phi = phi_transform(C)[0]
    N = C.shape[1]
    assert phi[N - 1] == w[0, N - 1]
    for i in range(N - 1):
        assert phi[i] == w[0, i] * phi[i + 1]


def test_phi_all_zero_challenge_is_all_ones():
    # c_j = 0 -> w_j = +1 everywhere -> every suffix product equals +1.
    C = np.zeros((5, 32), dtype=np.int8)
    np.testing.assert_array_equal(phi_transform(C), np.ones((5, 32)))
