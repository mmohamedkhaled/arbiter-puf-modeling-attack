"""Integration tests for the attack harness.

Kept fast (small CRP budgets and few seeds) so CI stays quick. The headline
sanity check -- that LR on ``phi(C)`` beats LR on raw bits on a bare Arbiter PUF
-- is the core empirical claim of the project, validated here at small scale.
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
    # Defining result: phi features make the PUF linearly separable; raw bits do not.
    # Margins are deliberately wide and seeds (5) enough that the assertion is
    # robust rather than dependent on a lucky draw.
    def make_puf(seed):
        return ArbiterPUF(n_stages=32, seed=seed)

    mean_phi, _ = run_attack(make_puf, lr_phi, n_crps=2000, n_seeds=5, n_test=1000)
    mean_raw, _ = run_attack(make_puf, lr_raw, n_crps=2000, n_seeds=5, n_test=1000)
    assert mean_phi > 0.90, f"LR(phi) should reach high accuracy, got {mean_phi}"
    assert mean_raw < 0.65, f"LR(raw) should stay near chance, got {mean_raw}"
