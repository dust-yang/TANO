# Experiments

Run from the repository root. The five seeds are `1 11 101 1001 2026`. Each method is trained once per seed; report the mean and sample standard deviation. HPL and SSR-RCUS on BD and downstream time-series forecasting on both datasets run on CUDA. All other experiments run on CPU. The paper uses PyTorch 2.6.0, CUDA 12.6, Intel Core i7-10750H, 16 GB RAM and RTX 2070 Max-Q (8 GB). Keep the software build and thread settings fixed.

## E1. Overall annotation performance

For each dataset (`tep`, `bd`) and seed, train TANO:

```bash
python code/main.py fewshot --process tep --seed 1
python code/main.py train --process tep --seed 1 --diagnostics
python -m experiments.E1.run --process tep
```

Run the last command after completing the five seeds. Repeat with `bd`. Intermediate few-shot and scoring outputs are retained for E2, E4 and E5; the main summary compares complete TANO against the five external baselines.

TEP baselines:

```bash
python experiments/E1/run_baselines.py --method all --repeats 1
```

BD baselines (repeat for all five seeds):

```bash
python experiments/E1/run_bd_baselines.py --method tcn --seed 1
python experiments/E1/run_bd_baselines.py --method mt --seed 1
python experiments/E1/run_bd_baselines.py --method timesiam --seed 1
python experiments/E1/run_bd_baselines.py --method hpl --seed 1 --device cuda --fast-cuda
python experiments/E1/run_bd_baselines.py --method rcus --seed 1 --device cuda --fast-cuda
```

Budgets: TCN 1200 updates, Mean Teacher 600 updates, HPL 10 epochs, SSR-RCUS 100 epochs, TimeSiam 100 pretraining and 50 fine-tuning epochs (fine-tuning LR 0.001). `--fast-cuda` permits nondeterministic cuDNN algorithms.

```bash
python -m experiments.E1.summary --process tep --baselines outputs/baselines
python -m experiments.E1.summary --process bd --baselines outputs/BD
python -m experiments.E1.analysis --process tep --baseline-runs RUN1 RUN2
```

For candidate analysis, replace `RUN1 RUN2` with the completed baseline run directories (one per method and seed, containing `final.json`, or their final checkpoint directories). Repeat with `--process bd` and BD runs. The analysis exports trajectories, change distributions, cosine/Wasserstein RSA, candidate rankings and aligned supports.

## E2. Ablation

| Variant | Shared candidate-conditioned actor | Dynamic response assistance |
|---|---|---|
| A1 | No | No |
| A2 | No | Yes |
| A3 | Yes | No |
| TANO | Yes | Yes |

```bash
python -m experiments.E2.run train --process tep --seed 1 --variant A1
python -m experiments.E2.run evaluate --process tep
```

Train A1–A3 for all five seeds and both datasets; evaluate after training. The complete model and few-shot initialization are reused from E1. Paired effects are exported with the summary.

## E3. Downstream label reuse

Fixed TANO annotation seed 1 and manual-subset seed 1; downstream training uses five seeds. Human label ratios: 0, 10, 25, 50, 75, 100%. MLP and RF use the same candidate features. Neural models use 1200 AdamW updates, batch size 32 and learning rate 0.001; RF uses 100 trees.

TEP: export the labels from the trained E1 seed-1 model (or supply the original fixed label library with `--labels`).

```bash
python -m experiments.E3.prepare_labels --seeds 1
python experiments/E3/code/main.py --task supervision --model rf --device cpu --seeds 1 11 101 1001 2026
python experiments/E3/code/main.py --task supervision --model mlp --device cpu --seeds 1 11 101 1001 2026
python experiments/E3/code/main.py --task response --device cuda --seeds 1 11 101 1001 2026
python experiments/E3/code/summarize.py
```

BD: the fixed E1 seed-1 labels are included in `data/downstream_labels/bd/`.

```bash
python experiments/E3/bd/main.py --task supervision --model rf --device cpu --seeds 1 11 101 1001 2026
python experiments/E3/bd/main.py --task supervision --model mlp --device cpu --seeds 1 11 101 1001 2026
python experiments/E3/bd/main.py --task response --device cuda --seeds 1 11 101 1001 2026
python experiments/E3/bd/summarize.py
```

To use newly generated BD annotations, run `python experiments/E3/bd/prepare_labels.py` after E1 and pass `--labels outputs/annotation_labels_bd` to the three BD commands. Use a clean output directory when changing labels. Each dataset has 100 supervision runs and 90 prediction runs. Prediction uses input history only (TEP: 25 steps; BD: 120 steps), stride 1 and identical response indices under Raw, TANO and GT alignment. The alignment is retrospective, using complete observed I/O records. Add `--plots` to a summary command if figures are needed.

## E4. Reference-label budget

```bash
python -m experiments.E4.run --process tep --budget 5
python -m experiments.E4.summary
```

Repeat for budgets 5, 10, 15 and 20 and both datasets. Budgets include calibration labels. Budget 20 reuses E1.

## E5. Unseen operating conditions

```bash
python -m experiments.E5.run --process tep --mode 1
python -m experiments.E5.summary --process tep
python -m experiments.E5.run --process bd
```

Run TEP Modes 1–6 before summarizing. Mode 6 and the six held-out BD conditions reuse E1.

## E6. Annotation analysis

```bash
python -m experiments.E6.run --process tep
python -m experiments.E6.run --process bd
```

NCC, TDMI, OE(1) and OE(2) use fixed integer offsets calibrated on the 20 reference labels. TANO uses E1 candidate probabilities. Review simulations rank windows by candidate support and assume correct selection from the available candidates.

## References

TANO implementation:

- Wang et al. (2024). [HyRSM++](https://doi.org/10.1016/j.patcog.2023.110110). *Pattern Recognition*, 147, 110110.
- Beck et al. (2024). [xLSTM](https://arxiv.org/abs/2405.04517). NeurIPS.
- Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS.
- Zaheer et al. (2017). [Deep Sets](https://arxiv.org/abs/1703.06114). NeurIPS.
- Jain et al. (2020). [Generalization to New Actions in Reinforcement Learning](https://proceedings.mlr.press/v119/jain20b.html). ICML.
- Deka et al. (2023). [ARC: Actor Residual Critic](https://proceedings.mlr.press/v205/deka23a.html). CoRL.
- Fujimoto et al. (2018). [Addressing Function Approximation Error in Actor-Critic Methods](https://proceedings.mlr.press/v80/fujimoto18a.html). ICML.
- Xu et al. (2025). [Uni-RL](https://papers.nips.cc/paper_files/paper/2025/hash/c0f721d329c1a10546869c783e866fb7-Abstract-Conference.html). NeurIPS.

E1 baselines and analysis:

- Bai et al. (2018). [TCN](https://arxiv.org/abs/1803.01271).
- Tarvainen and Valpola (2017). [Mean Teacher](https://arxiv.org/abs/1703.01780). NeurIPS.
- Sun et al. (2025). [Heteroscedastic Pseudo-Labels](https://doi.org/10.52202/085713-1136). NeurIPS.
- Li et al. (2026). [SSR-RCUS](https://ojs.aaai.org/index.php/AAAI/article/view/39487). AAAI.
- Dong et al. (2024). [TimeSiam](https://proceedings.mlr.press/v235/dong24e.html). ICML.
- Kriegeskorte et al. (2008). [Representational similarity analysis](https://doi.org/10.3389/neuro.06.004.2008). *Frontiers in Systems Neuroscience*.
- Peyré and Cuturi (2019). [Computational Optimal Transport](https://doi.org/10.1561/2200000073). *Foundations and Trends in Machine Learning*.

E3 downstream models:

- Rumelhart et al. (1986). [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0). *Nature*.
- Breiman (2001). [Random Forests](https://doi.org/10.1023/A:1010933404324). *Machine Learning*.
- Hochreiter and Schmidhuber (1997). [LSTM](https://doi.org/10.1162/neco.1997.9.8.1735). *Neural Computation*.
- Chen et al. (2023). [TSMixer](https://openreview.net/forum?id=wbpxTuXgm0). TMLR.
- Zeng et al. (2023). [DLinear](https://doi.org/10.1609/aaai.v37i9.26317). AAAI.
- Nie et al. (2023). [PatchTST](https://arxiv.org/abs/2211.14730). ICLR.
- Das et al. (2023). [TiDE](https://openreview.net/forum?id=pCbC3aQB5W). TMLR.
- Wang et al. (2024). [TimeMixer](https://arxiv.org/abs/2405.14616). ICLR.

E6 estimators:

- Kraskov et al. (2004). [Estimating mutual information](https://doi.org/10.1103/PhysRevE.69.066138). *Physical Review E*.
- Ljung (1999). *System Identification: Theory for the User*. Prentice Hall.
- Dong et al. (2017). [Identification of discrete-time output error model with time delay](https://doi.org/10.1016/j.jprocont.2016.11.007). *Journal of Process Control*.
