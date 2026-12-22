"""Runs an attack many times and reports the mean and standard deviation.

- ``make_puf(seed)`` builds a new PUF for each trial, so the spread of the results
  covers different PUFs as well as different challenges.
- ``attacker_factory()`` builds a new untrained attacker for each trial.

Trial ``i`` uses the same seeds for every PUF type and every attacker. Results for
different PUF types are therefore paired: they share the same ``theta`` and the same
challenges.
"""

from collections.abc import Callable, Iterable

import numpy as np
from sklearn.metrics import accuracy_score

from puf.base import PUF, Attacker

# Trial ``seed`` builds the PUF with ``seed`` and draws the challenges with
# ``DATA_RNG_OFFSET * seed + 7``, so the two seeds differ within every trial.
# Trial 0 draws its challenges with seed 7, which is also the PUF seed of trial 7.
# These are two different trials, and the seeds are kept so that the saved results
# stay reproducible.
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
    """Run an attacker against a PUF type over ``n_seeds`` trials.

    Parameters
    ----------
    make_puf : callable(seed) -> puf
        Factory returning a fresh PUF instance for each trial.
    attacker_factory : callable() -> attacker
        Factory returning a fresh, untrained attacker for each trial.
    n_crps : int
        Number of challenge response pairs (CRPs) used for training.
    n_seeds : int, default 30
        Number of trials.
    n_test : int, default 2000
        Number of separate CRPs used to measure accuracy in each trial.
    base_seed : int, default 0
        First trial seed; trial ``i`` uses seed ``base_seed + i``.

    Returns
    -------
    (mean, std) : tuple of floats
        Mean and standard deviation of test accuracy across trials. The standard
        deviation divides by ``n_seeds`` (numpy default), not by ``n_seeds - 1``.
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
    """Run the attack for each training size and return ``{n_crps: (mean, std)}``."""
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
