# TANO

Semi-supervised continuous time-delay annotation for industrial input–output data, based on few-shot relation learning, dynamic response assistance and a candidate-conditioned shared actor.

## Installation

Python 3.11/3.12 and PyTorch 2.6 (CPU or CUDA 12.6). The paper reports the Intel Core i7-10750H CPU, 16 GB RAM and NVIDIA RTX 2070 Max-Q (8 GB). TANO runs on CPU; HPL and SSR-RCUS on BD and neural downstream models use CUDA. The CPU thread count is controlled by `--threads` (default 4). Keep the software build and thread settings fixed when repeating a comparison. `requirements.txt` specifies compatible dependency ranges.

```bash
pip install -r requirements.txt
python data/verify.py
```

The processed TEP and Batch Distillation (BD) datasets are included in [data/](data/README.md). Model weights and generated annotations are not included.

## Training and evaluation

Run all commands from the repository root.

```bash
python code/main.py fewshot --process tep --seed 1
python code/main.py train --process tep --seed 1 --diagnostics
python code/main.py evaluate --process tep --seed 1
```

Use `--process bd` for BD and repeat for seeds 1, 11, 101, 1001 and 2026. TANO trains on CPU; `--threads` sets the thread count. Settings are in `code/settings.py`. Few-shot models and TANO results are saved in `results/fewshot/` and `results/TANO/`, respectively. The `--diagnostics` flag saves intermediate results for E1. Use `annotate` instead of `evaluate` to generate labels without reading evaluation truth.

## Experiments

For E1, E2, E4 and E6, repeat the TEP commands with `--process bd`.

### E1. Main comparison

```bash
python -m experiments.E1.run --process tep
python experiments/E1/run_baselines.py --method all --repeats 1
python experiments/E1/run_bd_baselines.py --method tcn --seed 1
python -m experiments.E1.summary --process tep --baselines outputs/baselines
python -m experiments.E1.summary --process bd --baselines outputs/BD
python -m experiments.E1.analysis --process tep
```

Baseline methods: `tcn`, `mt`, `hpl`, `rcus`, `timesiam`. Run each baseline once per seed for both datasets. Report the mean and sample standard deviation across the five seeds. Use `E1.analysis --baseline-runs` to include baseline candidate evidence. Add `--device cuda --fast-cuda` for nondeterministic GPU acceleration of HPL or SSR-RCUS.

### E2. Ablation

| Variant | Candidate-conditioned shared actor | Dynamic response assistance |
|---|---|---|
| A1 | No | No |
| A2 | No | Yes |
| A3 | Yes | No |
| TANO | Yes | Yes |

```bash
python -m experiments.E2.run train --process tep --seed 1 --variant A1
python -m experiments.E2.run evaluate --process tep
```

Train A1–A3 for all five seeds before evaluation.

### E3. Downstream label reuse

```bash
python -m experiments.E3.prepare_labels --seeds 1
python experiments/E3/code/main.py --task supervision --model rf --device cpu --seeds 1 11 101 1001 2026
python experiments/E3/code/main.py --task supervision --model mlp --device cuda --seeds 1 11 101 1001 2026
python experiments/E3/code/main.py --task response --device cuda --seeds 1 11 101 1001 2026
python experiments/E3/code/summarize.py --plots
```

The TANO labels and manual subsets use seed 1. Downstream training uses all five seeds. Ground-truth alignment is a retrospective reference. Response models: LSTM, TSMixer, DLinear, PatchTST, TiDE and TimeMixer.

### E4. Reference-label budget

```bash
python -m experiments.E4.run --process tep --budget 5
python -m experiments.E4.summary
```

Repeat for budgets 5, 10, 15 and 20, including calibration labels. Budget 20 reuses E1.

### E5. Operating-condition generalization

```bash
python -m experiments.E5.run --process tep --mode 1
python -m experiments.E5.summary --process tep
python -m experiments.E5.run --process bd
```

Repeat for TEP Modes 1–6, then summarize. Mode 6 and the six held-out BD conditions reuse E1.

### E6. Annotation analysis

```bash
python -m experiments.E6.run --process tep
```

NCC, TDMI, OE(1) and OE(2) are calibrated using the 20 reference labels and compared with TANO on the test set. The integer offset is fixed after calibration. Top-three review ceilings assume perfect human selection among the candidates.

## References

Data sources and construction: [data/README.md](data/README.md).

The implementation adapts published methods to the delay annotation task.

Core methods:
- HyRSM++: Wang et al., *Pattern Recognition*, 147, 110110 (2024). [DOI](https://doi.org/10.1016/j.patcog.2023.110110).
- xLSTM/sLSTM: Beck et al., NeurIPS 2024. [Paper](https://arxiv.org/abs/2405.04517).
- Transformer: Vaswani et al., NeurIPS 2017. [Paper](https://arxiv.org/abs/1706.03762).
- Shared set mapping: Zaheer et al., NeurIPS 2017. [Paper](https://arxiv.org/abs/1703.06114).
- Action representations: Jain et al., ICML 2020. [Paper](https://proceedings.mlr.press/v119/jain20b.html).
- Residual critic: Deka et al., CoRL 2023. [Paper](https://proceedings.mlr.press/v205/deka23a.html).
- Uni-RL: Xu et al., NeurIPS 2025. [Paper](https://papers.nips.cc/paper_files/paper/2025/hash/c0f721d329c1a10546869c783e866fb7-Abstract-Conference.html).

Labeling baselines:
- TCN: Bai et al. (2018). [Paper](https://arxiv.org/abs/1803.01271).
- Mean Teacher: Tarvainen and Valpola, NeurIPS 2017. [Paper](https://arxiv.org/abs/1703.01780).
- Heteroscedastic Pseudo-Labels: Sun et al., NeurIPS 2025. [DOI](https://doi.org/10.52202/085713-1136).
- SSR-RCUS: Li et al., AAAI 2026. [Paper](https://ojs.aaai.org/index.php/AAAI/article/view/39487).
- TimeSiam: Dong et al., ICML 2024. [Paper](https://proceedings.mlr.press/v235/dong24e.html).

Downstream models:
- LSTM: Hochreiter and Schmidhuber, *Neural Computation* (1997). [DOI](https://doi.org/10.1162/neco.1997.9.8.1735).
- TSMixer: Chen et al., TMLR 2023. [Paper](https://openreview.net/forum?id=wbpxTuXgm0).
- DLinear: Zeng et al., AAAI 2023. [DOI](https://doi.org/10.1609/aaai.v37i9.26317).
- PatchTST: Nie et al., ICLR 2023. [Paper](https://arxiv.org/abs/2211.14730).
- TiDE: Das et al., TMLR 2023. [Paper](https://openreview.net/forum?id=pCbC3aQB5W).
- TimeMixer: Wang et al., ICLR 2024. [Paper](https://arxiv.org/abs/2405.14616).

TDMI uses the nearest-neighbor mutual-information estimator of Kraskov, Stögbauer and Grassberger, *Physical Review E* 69, 066138 (2004), [DOI](https://doi.org/10.1103/PhysRevE.69.066138).
