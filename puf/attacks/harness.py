"""Experiment harness for the modeling-attack study.

The harness decouples *what* is attacked from *how* it is attacked:

- ``make_puf(seed)`` is a factory returning a fresh PUF instance for each trial,
  so the reported statistics reflect variability across both PUF instances
  (different secret ``theta``) and challenge samples. This is the statistically
  sound design: each of the ``n_seeds`` trials is an independent draw.
- ``attacker_factory()`` returns a fresh, untrained attacker per trial, so no
  state leaks between runs.

Results are reported as mean +/- std over the trials, never a single run.
"""

from collections.abc import Callable, Iterable

import numpy as np
from sklearn.metrics import accuracy_score

from puf.base import PUF, Attacker

# Offset between a trial's PUF-construction seed and its data-sampling seed.
# This decorrelates the two RNG streams so that varying the trial seed changes
# BOTH the PUF instance (secret theta) AND the challenge sample, without the two
# streams ever colliding for small seeds.
DATA_RNG_OFFSET = 10_000


def _single_run(
    make_puf: Callable[[int], PUF],
    attacker_factory: Callable[[], Attacker],
    n_crps: int,
    n_test: int,
    seed: int,
) -> float:
    """One trial: build PUF + attacker, sample CRPs, fit, return test accuracy."""
    puf = make_puf(seed)
    attacker = attacker_factory()
    rng = np.random.default_rng(DATA_RNG_OFFSET * seed + 7)

    n_stages = puf.n_stages
    train_c = rng.integers(0, 2, size=(n_crps, n_stages), dtype=np.int8)
    train_y = puf.response(train_c)
    test_c = rng.integers(0, 2, size=(n_test, n_stages), dtype=np.int8)
    test_y = puf.response(test_c)

    attacker.fit(train_c, train_y)
    pred = attacker.predict(test_c)
    return float(accuracy_score(test_y, pred))


def run_attack(
    make_puf: Callable[[int], PUF],
    attacker_factory: Callable[[], Attacker],
    n_crps: int,
    n_seeds: int = 30,
    n_test: int = 2000,
    base_seed: int = 0,
) -> tuple[float, float]:
    """Run an attacker against a PUF family over ``n_seeds`` independent trials.

    Parameters
    ----------
    make_puf : callable(seed) -> puf
        Factory returning a fresh PUF instance for each trial.
    attacker_factory : callable() -> attacker
        Factory returning a fresh, untrained attacker for each trial.
    n_crps : int
        Number of challenge-response pairs given to the attacker for training.
    n_seeds : int, default 30
        Number of independent trials (mean/std are computed over these).
    n_test : int, default 2000
        Number of held-out CRPs used to measure test accuracy per trial.
    base_seed : int, default 0
        First trial seed; trial ``i`` uses seed ``base_seed + i``.

    Returns
    -------
    (mean, std) : tuple of floats
        Mean and standard deviation of test accuracy across trials.
    """
    accs = [
        _single_run(make_puf, attacker_factory, n_crps, n_test, base_seed + i)
        for i in range(n_seeds)
    ]
    return float(np.mean(accs)), float(np.std(accs))


def learning_curve(
    make_puf: Callable[[int], PUF],
    attacker_factory: Callable[[], Attacker],
    crp_budgets: Iterable[int],
    n_seeds: int = 30,
    n_test: int = 2000,
    base_seed: int = 0,
) -> dict[int, tuple[float, float]]:
    """Sweep the CRP budget and return ``{n_crps: (mean, std)}`` per point."""
    return {
        int(n): run_attack(
            make_puf,
            attacker_factory,
            n_crps=int(n),
            n_seeds=n_seeds,
            n_test=n_test,
            base_seed=base_seed,
        )
        for n in crp_budgets
    }
