"""Compare the attack with the accuracies published by Rührmair et al. (CCS 2010).

Trains logistic regression on phi(C) with the three training sizes that the paper
reports for a 64 stage Arbiter PUF, and writes the results next to the published values
in experiments/results/paper_comparison.csv.

The setups are not identical. The paper trained with RProp, while this project uses the
L-BFGS solver of scikit-learn. The PUFs and challenges are simulated here and are not
those of the paper, whose PUF model also has a constant term.
"""

import csv
from pathlib import Path

from puf import ArbiterPUF
from puf.attacks import lr_phi, run_attack

N_STAGES = 64
N_SEEDS = 30
N_TEST = 10_000

# Training CRPs and published accuracy, from Table 1 of the paper:
# https://doi.org/10.1145/1866307.1866335
PAPER_ACCURACY = {640: 0.95, 2555: 0.99, 18050: 0.999}

CSV_PATH = Path(__file__).resolve().parent / "results" / "paper_comparison.csv"


def make_puf(seed: int) -> ArbiterPUF:
    return ArbiterPUF(n_stages=N_STAGES, seed=seed)


def main() -> None:
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["n_crps", "paper_accuracy", "mean_accuracy", "std"])
        for n_crps, paper_accuracy in PAPER_ACCURACY.items():
            mean, std = run_attack(
                make_puf, lr_phi, n_crps=n_crps, n_seeds=N_SEEDS, n_test=N_TEST
            )
            writer.writerow([n_crps, paper_accuracy, mean, std])
            print(
                f"{n_crps:6d} CRPs | paper {paper_accuracy:.3f} | "
                f"this project {mean:.5f} ± {std:.5f}"
            )
    print(f"Saved to {CSV_PATH}")


if __name__ == "__main__":
    main()
