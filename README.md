# TANO

TANO is a semi-supervised framework for automatic time-delay annotation in continuous industrial input–output data. It learns delay relations from a small reference set and unlabeled observations, then uses sequential decision-making to generate delay labels and candidate distributions.

The framework combines few-shot relation learning, local relation learning with dynamic response assistance, and a parameter-shared candidate-conditioned actor with explicit value decomposition.

## Installation

Python 3.11/3.12 and PyTorch 2.6.0 are recommended. Install the CPU or CUDA 12.6 build of PyTorch as appropriate, then install the remaining dependencies.

```bash
pip install -r requirements.txt
python data/verify.py
```

## Usage

Run from the repository root:

```bash
python code/main.py fewshot --process tep --seed 1
python code/main.py train --process tep --seed 1
python code/main.py evaluate --process tep --seed 1
```

Use `--process bd` for Batch Distillation. HPL and SSR-RCUS on BD and downstream time-series forecasting on both datasets run on CUDA. All other experiments run on CPU. Use `annotate` in place of `evaluate` to generate annotations without reading evaluation truth. `--threads` controls CPU threads. Training settings are in `code/settings.py`.

- [`code/`](code/): TANO implementation.
- [`data/`](data/README.md): datasets and construction details.
- [`experiments/`](experiments/README.md): experiment commands, settings and references.

Model weights and run outputs are generated locally.
