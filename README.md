# Arbiter PUF: Modeling Attack and Simple Obfuscations

A simulation study of how well logistic regression, a known attack, learns to predict a
64 stage Arbiter PUF, and whether three simple obfuscations or 5% response noise change
that.

**Main result:** after training on 4000 challenge response pairs (CRPs), the attack
predicts 99.3% of new responses of the plain PUF, averaged over 30 simulated PUFs. XOR
masks on the input or output do not help. A secret permutation of the challenge bits
stops only this attacker, which assumes the standard bit order.

[![CI](https://github.com/mmohamedkhaled/arbiter-puf-modeling-attack/actions/workflows/ci.yml/badge.svg)](https://github.com/mmohamedkhaled/arbiter-puf-modeling-attack/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Status:** individual project, version 0.2.0. The experiments described here are
complete. All results come from software simulation. No FPGA or chip was measured.

## Problem

A Physical Unclonable Function (PUF) turns small manufacturing differences in a chip
into responses that should be unique to that chip. A verifier can send a challenge and
check the response. This only works if nobody else can predict the responses. If an
attacker can train a model on observed challenge response pairs (CRPs), the model can
answer in place of the chip.

The attack on the plain Arbiter PUF is well known (Rührmair et al., CCS 2010) and is not
new here. This project measures what happens to it when simple changes are added around
the PUF.

### Threat model

- **Protected:** the PUF responses to new challenges.
- **Attacker knows:** the PUF type, the number of stages, and a set of CRPs with random
  challenges.
- **Attacker does not know:** the PUF weights, the XOR masks, the permutation, or that a
  permutation is used.
- **Success measure:** the share of correct predictions on 2000 new challenges (10,000
  in the comparison with the original paper).
- **Out of scope:** side channels, chosen challenges, repeated measurements of the same
  challenge, attacks that try to recover the permutation, and stronger designs such as
  XOR, Feed Forward and Interpose PUFs.

## How it works

The simulated PUF computes a delay difference `Δ` from the challenge bits `c₁ … c₆₄`
and secret weights `θ`, and outputs its sign as one bit:

```
φᵢ(C) = (1 − 2cᵢ) · (1 − 2cᵢ₊₁) · … · (1 − 2c₆₄)
Δ(C)  = θ₁φ₁(C) + … + θ₆₄φ₆₄(C)
r(C)  = 1 if Δ(C) > 0, else 0
```

`Δ` is linear in the public features `φ(C)`, but not in the raw bits. Logistic
regression on `φ(C)` can therefore learn weights that play the role of `θ`.

```
challenge C ──► input mask or permutation ──► Arbiter PUF ──► output mask or noise ──► response r
     │                                                                                     │
     └────────────► φ(C) or raw bits ────────► logistic regression ◄───────────────────────┘
```

Each experiment uses at most one of the four changes. In each trial, a new PUF and new
challenges are drawn, the attacker trains on one set of CRPs, and accuracy is measured
on a separate set.

## Results

Test accuracy after training on 4000 CRPs, mean ± standard deviation over 30 trials.
Source: [obfuscation_matrix.csv](experiments/results/obfuscation_matrix.csv), produced
by [obfuscation.ipynb](experiments/obfuscation.ipynb).

| PUF               | LR on raw bits (baseline attacker) | LR on `φ(C)`  |
| ----------------- | :--------------------------------: | :-----------: |
| plain             |           0.521 ± 0.023            | 0.993 ± 0.002 |
| 5% response noise |           0.513 ± 0.022            | 0.919 ± 0.007 |
| input XOR mask    |           0.523 ± 0.029            | 0.993 ± 0.002 |
| output XOR mask   |           0.521 ± 0.023            | 0.993 ± 0.002 |
| stage permutation |           0.520 ± 0.025            | 0.525 ± 0.026 |

Trial `i` uses the same PUF weights and challenges in every row. This is why the plain
and output mask rows are identical.

![Accuracy of logistic regression on phi for each PUF](experiments/results/figures/headline_bars.png)

- **The XOR masks do not help.** An input mask only flips fixed signs in `θ`, and an
  output mask only swaps the two class labels. The attacker learns the changed weights
  just as easily.
- **Noise is not a defense.** The test responses are noisy too, so even a perfect model
  would score 0.95 on average. A score of 0.919 on noisy responses corresponds to about
  0.966 on noiseless ones (`0.919 = 0.05 + 0.90 × 0.966`).
- **Permutation stops this attacker only.** The attacker computes `φ(C)` in the standard
  bit order, which no longer matches the PUF. This does not show that the permuted PUF
  is secure. An attacker who knows or recovers the permutation is back to the plain PUF.
- **Values slightly above 0.5 are expected.** `φ₁` is the product of all 64 signs, so a
  permutation cannot change it. `φ₆₄` depends on one raw bit. In each case the attacker
  can still learn one of the 64 terms.

The learning curve uses 10 trials per point. On the plain PUF, accuracy is about 0.94
with 500 CRPs and 0.974 with 1000. The curves for the plain PUF and the input mask
almost overlap. Source: [learning_curve.csv](experiments/results/learning_curve.csv).

![Accuracy against the number of training CRPs](experiments/results/figures/learning_curve.png)

The shorter [attack.ipynb](attack.ipynb) shows the attack on one PUF with 8000 training
CRPs. It reaches 0.9945 with `φ(C)` and 0.5065 with raw bits.

### Comparison with the original paper

Rührmair et al. (CCS 2010) report how many CRPs their logistic regression needed to
reach three target accuracies on a simulated 64 stage Arbiter PUF. This project trains
on the same numbers of CRPs. Its values are the mean ± standard deviation over 30 trials.

| Training CRPs | Paper | This project   |
| ------------: | :---: | :------------: |
|           640 | 0.95  | 0.956 ± 0.006  |
|          2555 | 0.99  | 0.988 ± 0.002  |
|         18050 | 0.999 | 0.998 ± 0.0004 |

Sources: Table 1 of the [paper](https://mediatum.ub.tum.de/doc/1287479/document.pdf), and
[paper_comparison.csv](experiments/results/paper_comparison.csv), produced by
[paper_comparison.py](experiments/paper_comparison.py).

The results are close but not identical, and the setup differs. The paper trained with
RProp, while this project uses the L-BFGS solver from scikit-learn. The paper averaged
over 5 training sets, and its PUF model has a constant term that this project leaves
out. Both used 10,000 test CRPs. The comparison is a check of this implementation, not a
new result. It does not show which difference causes the small gaps.

## Repository structure

```
puf/models/        arbiter.py (the PUF), obfuscated.py (masks, permutation, noise)
puf/attacks/       features.py (φ), models.py (the attackers), harness.py (repeated trials)
puf/base.py        shared interfaces
experiments/       obfuscation.ipynb (the study), paper_comparison.py (comparison with the
                   original paper) and results/ (tables and figures)
attack.ipynb       short demo on one PUF
generate_data.py   creates data/crps.csv for the demo
tests/             unit tests
```

## Install and run

You need Python 3.12. Other versions were not tested.

Create and activate a virtual environment. On Linux or macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the package and its pinned dependencies:

```bash
python -m pip install -r requirements-dev.txt -e .
```

Reproduce the main results table, the learning curve and both figures:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace experiments/obfuscation.ipynb
```

Reproduce the comparison with the original paper:

```bash
python experiments/paper_comparison.py
```

In my tests, installation took about two minutes. The study took about 20 to 30 seconds
on Windows and a little over two minutes on Linux under WSL. The comparison took about 5
seconds on Windows. Both commands overwrite their files in `experiments/results/`, and
the first one also overwrites the notebook.

Recreate the demo dataset and run the demo:

```bash
python generate_data.py
python -m jupyter nbconvert --to notebook --execute --inplace attack.ipynb
```

Run the checks. pypuf is optional and is used only by two tests:

```bash
python -m pip install --no-deps pypuf==3.2.1
python -m pytest
ruff check .
mypy --strict puf/
```

Expect 30 passing tests, or 28 passed and 1 skipped without pypuf. The tests compare
`φ` with a direct calculation and with [pypuf](https://github.com/nils-wisiol/pypuf),
and compare the delay model with a simulated race between two signals. They do not check
the accuracy numbers above.

All seeds are fixed. A full rerun of the study in December 2026 gave exactly the same CSV
files on Windows 11 (Python 3.12.10) and on Ubuntu 26.04 under WSL (Python 3.12.16), on
the same PC. The comparison with the paper was run on Windows only. Other package
versions or processors may change the last digits.

## Limitations and next steps

- **The permutation was not attacked directly.** The next step is an attacker who
  recovers the bit order from CRPs, for example from the correlation between responses
  and products of bits.
- **The PUF model is simplified.** The exact delay model has one more constant term, and
  all weights here are drawn from the same distribution. The formulas are in
  [arbiter.py](puf/models/arbiter.py).
- **The noise model is simplified.** Every response flips with the same probability. In a
  real Arbiter PUF, responses with a small delay difference are less stable. Noise was
  tested with one rate and one training size.
- **One type of attacker.** Only logistic regression was used in the study.
- **Demo dataset.** `generate_data.py` uses one seed for both the PUF and the challenges.
  The study uses different seeds within each trial.

## Contribution and AI use

I did this project without other people. I used Claude, an AI assistant from Anthropic,
from the start. It helped write the code, tests, notebooks and documentation. In December
2026 it also audited the repository, corrected claims, rewrote the README and added the
comparison with the original paper. I am responsible for the content and the results.

## Related work

- U. Rührmair, F. Sehnke, J. Sölter, G. Dror, S. Devadas, J. Schmidhuber. *Modeling
  Attacks on Physical Unclonable Functions.* ACM CCS 2010.
  [10.1145/1866307.1866335](https://doi.org/10.1145/1866307.1866335).
  The source of the attack.
- U. Rührmair et al. *PUF Modeling Attacks on Simulated and Silicon Data.* IEEE TIFS
  8(11), 2013. [10.1109/TIFS.2013.2279798](https://doi.org/10.1109/TIFS.2013.2279798).
- G. E. Suh, S. Devadas. *Physical Unclonable Functions for Device Authentication and
  Secret Key Generation.* DAC 2007.
  [10.1145/1278480.1278484](https://doi.org/10.1145/1278480.1278484).
- M. Majzoobi, F. Koushanfar, M. Potkonjak. *Lightweight Secure PUFs.* ICCAD 2008.
  [10.1109/ICCAD.2008.4681648](https://doi.org/10.1109/ICCAD.2008.4681648).
  A design that transforms the challenge before it reaches the PUF.
- N. Wisiol et al. *Breaking the Lightweight Secure PUF: Understanding the Relation of
  Input Transformations and Machine Learning Resistance.* CARDIS 2019.
  [ePrint 2019/799](https://eprint.iacr.org/2019/799).
- N. Wisiol et al. *pypuf: Cryptanalysis of Physically Unclonable Functions.* Zenodo.
  [10.5281/zenodo.3901410](https://doi.org/10.5281/zenodo.3901410). Used in the tests.

## Licence

[MIT](LICENSE). pypuf is licensed under GPL 3. It is used only in the tests and is not
included in this repository. To cite this project, see [CITATION.cff](CITATION.cff).
