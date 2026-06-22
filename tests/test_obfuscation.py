"""Tests for the obfuscation wrappers in :mod:`puf.models.obfuscated`.

The headline test is :func:`test_input_mask_is_absorbed_by_theta`: it proves
algebraically AND behaviorally that XOR-masking the challenge provides no
resistance to the canonical LR-``phi`` attack, because the mask collapses to a
sign flip of ``theta``. The remaining tests pin down wrapper mechanics.
"""

import numpy as np

from puf import ArbiterPUF, phi_transform
from puf.models import (
    InputMaskedPUF,
    NoisyArbiterPUF,
    OutputMaskedPUF,
    PermutedStagePUF,
)

# --- Input XOR-mask: the central "no resistance" result ----------------------

def test_input_mask_phi_invariance_lemma():
    # (1 - 2 (c XOR m)) = (1 - 2 c)(1 - 2 m), so
    # phi_i(C XOR m) = phi_i(C) * prod_{j>=i} (1 - 2 m_j) = phi_i(C) * phi_i(m).
    rng = np.random.default_rng(0)
    N = 24
    C = rng.integers(0, 2, size=(50, N), dtype=np.int8)
    m = rng.integers(0, 2, size=N, dtype=np.int8)

    phi_C = phi_transform(C)
    phi_masked = phi_transform(np.bitwise_xor(C, m))
    mask_signs = phi_transform(m.reshape(1, N))[0]  # suffix-product signs of the mask

    np.testing.assert_array_equal(phi_masked, phi_C * mask_signs)
    assert set(np.unique(mask_signs)).issubset({-1, 1})


def test_input_mask_is_absorbed_by_theta():
    # The masked PUF is behaviorally identical to a BARE PUF with
    # theta' = theta (*) phi(m). Therefore an LR-phi attacker faces the exact
    # same linear problem as on the unmasked PUF -- no added resistance.
    N = 32
    inner = ArbiterPUF(n_stages=N, seed=0)
    theta = inner.theta.copy()
    m = np.random.default_rng(1).integers(0, 2, size=N, dtype=np.int8)
    mask_signs = phi_transform(m.reshape(1, N))[0]

    masked = InputMaskedPUF(inner, mask=m)
    equivalent_bare = ArbiterPUF(n_stages=N, seed=0)
    equivalent_bare.theta = theta * mask_signs  # absorbed secret

    C = np.random.default_rng(2).integers(0, 2, size=(200, N), dtype=np.int8)
    np.testing.assert_array_equal(masked.response(C), equivalent_bare.response(C))


# --- Output XOR-mask: a trivial global label flip ----------------------------

def test_output_mask_flip_zero_is_identity():
    inner = ArbiterPUF(n_stages=16, seed=3)
    wrapped = OutputMaskedPUF(inner, flip_bit=0)
    C = np.random.default_rng(4).integers(0, 2, size=(40, 16), dtype=np.int8)
    np.testing.assert_array_equal(wrapped.response(C), inner.response(C))


def test_output_mask_flip_one_is_complement():
    inner = ArbiterPUF(n_stages=16, seed=3)
    wrapped = OutputMaskedPUF(inner, flip_bit=1)
    C = np.random.default_rng(4).integers(0, 2, size=(40, 16), dtype=np.int8)
    np.testing.assert_array_equal(wrapped.response(C), 1 - inner.response(C))


# --- Noise: binary symmetric channel on the response -------------------------

def test_noise_zero_rate_equals_inner():
    inner = ArbiterPUF(n_stages=16, seed=5)
    noisy = NoisyArbiterPUF(inner, noise_rate=0.0, seed=0)
    C = np.random.default_rng(6).integers(0, 2, size=(100, 16), dtype=np.int8)
    np.testing.assert_array_equal(noisy.response(C), inner.response(C))


def test_noise_unit_rate_is_complement():
    inner = ArbiterPUF(n_stages=16, seed=5)
    noisy = NoisyArbiterPUF(inner, noise_rate=1.0, seed=0)
    C = np.random.default_rng(6).integers(0, 2, size=(100, 16), dtype=np.int8)
    np.testing.assert_array_equal(noisy.response(C), 1 - inner.response(C))


def test_noise_response_is_binary():
    inner = ArbiterPUF(n_stages=16, seed=7)
    noisy = NoisyArbiterPUF(inner, noise_rate=0.2, seed=0)
    C = np.random.default_rng(8).integers(0, 2, size=(200, 16), dtype=np.int8)
    assert set(np.unique(noisy.response(C))).issubset({0, 1})


def test_noise_rejects_invalid_rate():
    inner = ArbiterPUF(n_stages=8, seed=0)
    for bad in (-0.1, 1.1):
        try:
            NoisyArbiterPUF(inner, noise_rate=bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for noise_rate={bad}")


# --- Stage permutation -------------------------------------------------------

def test_permutation_response_matches_inner_on_permuted_challenge():
    inner = ArbiterPUF(n_stages=20, seed=9)
    perm = np.random.default_rng(10).permutation(20)
    wrapped = PermutedStagePUF(inner, perm=perm)
    C = np.random.default_rng(11).integers(0, 2, size=(60, 20), dtype=np.int8)
    np.testing.assert_array_equal(wrapped.response(C), inner.response(C[..., perm]))


def test_permutation_rejects_non_permutation():
    inner = ArbiterPUF(n_stages=8, seed=0)
    try:
        PermutedStagePUF(inner, perm=np.array([0, 1, 2, 3, 4, 5, 6, 6]))
    except ValueError:
        return
    raise AssertionError("expected ValueError for an invalid permutation")


# --- Shared interface / composition ------------------------------------------

def test_wrappers_expose_n_stages():
    inner = ArbiterPUF(n_stages=37, seed=0)
    assert InputMaskedPUF(inner, seed=0).n_stages == 37
    assert OutputMaskedPUF(inner, flip_bit=1).n_stages == 37
    assert NoisyArbiterPUF(inner, noise_rate=0.1, seed=0).n_stages == 37
    assert PermutedStagePUF(inner, seed=0).n_stages == 37


def test_wrappers_compose():
    # Noisy(InputMasked(Arbiter)) is a valid PUF with the shared interface.
    base = ArbiterPUF(n_stages=24, seed=0)
    nested = NoisyArbiterPUF(InputMaskedPUF(base, seed=1), noise_rate=0.05, seed=2)
    assert nested.n_stages == 24
    C = np.random.default_rng(3).integers(0, 2, size=(50, 24), dtype=np.int8)
    out = nested.response(C)
    assert out.shape == (50,) and set(np.unique(out)).issubset({0, 1})
