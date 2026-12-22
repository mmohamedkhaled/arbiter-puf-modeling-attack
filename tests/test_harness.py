"""Tests that run the full attack at a small scale.

They use small PUFs, few CRPs and few seeds to stay fast. They do not reproduce the
numbers in the README. The study notebook does that.
"""

from puf import ArbiterPUF
from puf.attacks import lr_phi, lr_raw, run_attack


def test_run_attack_returns_mean_std_in_unit_interval():
    def make_puf(seed):
        return ArbiterPUF(n_stages=16, seed=seed)

    mean, std = run_attack(make_puf, lr_phi, n_crps=1000, n_seeds=3, n_test=500)
    assert 0.0 <= mean <= 1.0
    assert std >= 0.0


def test_lr_phi_beats_lr_raw_on_bare_arbiter():
    # The limits are wide so that the test does not depend on a lucky seed.
    def make_puf(seed):
        return ArbiterPUF(n_stages=32, seed=seed)

    mean_phi, _ = run_attack(make_puf, lr_phi, n_crps=2000, n_seeds=5, n_test=1000)
    mean_raw, _ = run_attack(make_puf, lr_raw, n_crps=2000, n_seeds=5, n_test=1000)
    assert mean_phi > 0.90, f"LR(phi) should reach high accuracy, got {mean_phi}"
    assert mean_raw < 0.65, f"LR(raw) should stay near chance, got {mean_raw}"
