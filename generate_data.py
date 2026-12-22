"""Generate the dataset of challenge response pairs (CRPs) used by attack.ipynb.

Builds one fixed simulated Arbiter PUF, gives it 10,000 random binary challenges and
records each response. The result is written to data/crps.csv with the columns
c1..c64 and response.
"""

import csv
import os

import numpy as np
from numpy.typing import NDArray

from puf.models.arbiter import ArbiterPUF

N_CRPS = 10_000
N_STAGES = 64
SEED = 42

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CSV_PATH = os.path.join(DATA_DIR, "crps.csv")


def build_puf(n_stages: int = N_STAGES, seed: int = SEED) -> ArbiterPUF:
    return ArbiterPUF(n_stages=n_stages, seed=seed)


def generate_crps(
    n_crps: int = N_CRPS,
    n_stages: int = N_STAGES,
    seed: int = SEED,
) -> tuple[NDArray[np.int8], NDArray[np.int64]]:
    """Return (challenges, responses) for a newly built PUF.

    The PUF weights and the challenges are both drawn with ``seed``, so they come
    from the same random stream. This is kept because separate seeds would change
    the committed dataset.
    """
    puf = build_puf(n_stages=n_stages, seed=seed)
    rng = np.random.default_rng(seed)
    challenges = rng.integers(0, 2, size=(n_crps, n_stages), dtype=np.int8)
    responses = puf.response(challenges)
    return challenges, responses


def save_csv(
    challenges: NDArray[np.int8],
    responses: NDArray[np.int64],
    path: str = CSV_PATH,
) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n_stages = challenges.shape[1]
    header = [f"c{i + 1}" for i in range(n_stages)] + ["response"]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for ch, r in zip(challenges, responses, strict=True):
            writer.writerow(ch.tolist() + [int(r)])
    return path


def main() -> None:
    challenges, responses = generate_crps()
    path = save_csv(challenges, responses)
    ones = int(responses.sum())
    print(f"Generated {challenges.shape[0]} CRPs ({N_STAGES}-bit challenges).")
    print(f"Response balance: {ones} ones / {challenges.shape[0] - ones} zeros.")
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
