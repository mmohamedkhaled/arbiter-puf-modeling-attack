# Arbiter PUF — Modeling Attacks & Obfuscation Effectiveness

> A reproducibility-focused simulation study of the canonical logistic-regression
> attack on a 64-stage Arbiter PUF, quantifying how four lightweight obfuscations
> hold up under 30 independent trials.

[![CI](https://img.shields.io/github/actions/workflow/status/mmohamedkhaled/arbiter-puf-modeling-attack/ci.yml?branch=main&label=tests)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## Project Overview

This project is a **rigorous, reproducibility-focused simulation study** of the
canonical logistic-regression modeling attack (Rührmair et al., CCS 2010) on a
noiseless **64-stage Arbiter PUF**. Rather than propose a new attack, it
**quantifies the effectiveness of four lightweight obfuscations** — input/output
XOR-masking, response noise, and stage permutation — using **30 independent
trials** per configuration with full statistical reporting (mean ± std). The
codebase is small, fully tested, and validated against an independent reference
simulator.

## Background

An Arbiter PUF races a signal down two delay paths and outputs a bit depending
on which path wins. Its delay difference is **linear** in a public feature vector
`φ(C)`, but highly non-linear in the raw challenge bits:

```
Δ(C) = Σᵢ θᵢ · φᵢ(C),     φᵢ(C) = ∏ⱼ₌ᵢᴺ (1 − 2·cⱼ)
```

The secret `θ` is recovered by logistic regression on `φ(C)` — **no silicon
access required**, just a few thousand intercepted Challenge-Response Pairs.

## Results

Test accuracy at 4000 CRPs, **mean ± std over 30 trials** (fresh PUF instance
and fresh challenge sample per trial). Full data in
[`experiments/results/obfuscation_matrix.csv`](experiments/results/obfuscation_matrix.csv).

| Obfuscation            | LR (raw bits) | LR (`φ`) — canonical |
| ---------------------- | :-----------: | :------------------: |
| baseline (plain)       |    0.521      |      **0.993**       |
| noise 5% (reliability) |    0.513      |  0.919 (→ 0.95 cap)  |
| input XOR-mask         |    0.523      |      **0.993**       |
| output XOR-mask        |    0.521      |      **0.993**       |
| stage permutation      |    0.520      |      **0.525**       |

![headline](experiments/results/figures/headline_bars.png)

- **Input / output XOR-masking fails (~99.3%)** — XOR in the `{0,1}` domain
  becomes a sign flip in the `{±1}` domain, so masking is provably absorbed
  straight into `θ` and buys nothing.
- **Response noise plateaus at 0.919** — every attacker degrades toward
  `1 − noise_rate`, the information-theoretic ceiling of a noisy channel.
- **Stage permutation works (0.525)** — `φ` is a suffix product, so permuting the
  bits reshapes the feature space and destroys the linear separability the LR
  attack depends on; it is the only obfuscation here that resists.

![learning curve](experiments/results/figures/learning_curve.png)

## Testing & Architecture

The project is built around a **28-test pytest suite** that locks down every
claim: `φ` against a brute-force suffix product, `delay = θ·φ`, response sign
correctness, the input-mask algebra, and end-to-end attack sanity. Every result
in the table above is reproducible from a clean clone.

The importable `puf` package passes **`mypy --strict` with zero warnings** and a
**`ruff` lint pass** — both enforced in CI alongside the test suite. The headline
matrix regenerates **bit-identically** from the committed seeds (the 30-seed ×
4000-CRP run reproduces every mean/std in
[`obfuscation_matrix.csv`](experiments/results/obfuscation_matrix.csv) to full
floating-point precision).

**`pypuf` is used strictly as an independent ground truth for testing** — never
imported at runtime. Our `delay` matches `pypuf`'s `LTFArray.ltf_eval` to `1e-9`
on identical inputs. This isolation lets the main package **avoid `pypuf`'s
`tensorflow~=2.4.0` dependency pin (broken on Python 3.12)** and **remain
MIT-licensed**, while still cross-validating against the field's reference tool.

```
puf/
  base.py            # PUF / Attacker structural protocols
  models/   arbiter.py (PUF) · obfuscated.py (noise / input-mask / output-mask / permute)
  attacks/  features.py (φ) · models.py (lr_raw / lr_phi / mlp_phi) · harness.py (n_seeds stats)
attack.ipynb          # short pedagogical demo of the LR-phi attack
experiments/   obfuscation.ipynb (study) · results/ (committed CSV + figures)
tests/         phi · model · obfuscation · harness · pypuf_parity · smoke
```

## Quick Start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .                          # install the `puf` package

python generate_data.py                   # regenerate data/crps.csv
pytest                                    # 28 tests
ruff check . && mypy --strict puf/        # lint + strict type check
jupyter notebook experiments/obfuscation.ipynb   # reproduce the study
```

## Limitations & Future Work

- Only the canonical **linear** attacker is measured here. Whether a flexible
  model (the provided `puf.attacks.mlp_phi`, or one that searches over
  permutations) recovers the permuted PUF is left open.
- The PUF is noiseless except for the explicit `NoisyArbiterPUF` wrapper; real
  silicon adds further unreliability.
- Hardened architectures (XOR-PUF, Feed-Forward, Interpose PUF) are out of scope.

## References

- U. Rührmair, F. Sehnke, J. Sölter, G. Dror, S. Devadas, J. Schmidhuber.
  *Modeling Attacks on Physical Unclonable Functions.* ACM CCS 2010.
  DOI [10.1145/1866307.1866335](https://doi.org/10.1145/1866307.1866335).
- U. Rührmair et al. *PUF Modeling Attacks on Simulated and Silicon Data.*
  IEEE TIFS 8(11), 2013. DOI [10.1109/TIFS.2013.2279798](https://doi.org/10.1109/TIFS.2013.2279798).
- G. E. Suh, S. Devadas. *Physical Unclonable Functions for Device Authentication
  and Secret Key Generation.* DAC 2007. DOI [10.1145/1278480.1278484](https://doi.org/10.1145/1278480.1278484).
- N. Wisiol et al. *pypuf: Cryptanalysis of Physically Unclonable Functions.*
  Zenodo. DOI [10.5281/zenodo.3901410](https://doi.org/10.5281/zenodo.3901410).

---

**Author:** Mohamed Khaled — see [CITATION.cff](CITATION.cff). Licensed under the
[MIT License](LICENSE).
