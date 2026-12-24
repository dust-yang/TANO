# Semi-synthetic industrial I/O datasets

The inputs are derived from public industrial data; the outputs are synthesized. The labels represent injected integer input delays, excluding response-model inertia.

| Dataset | Sampling interval | Window (samples) | Candidates (samples) | Reference labels | Training windows | Test windows |
| ------- | ----------------: | ---------------: | -------------------: | ---------------: | ---------------: | -----------: |
| TEP     |              36 s |              100 |                0–25 |               20 |            1,065 |          426 |
| BD      |               1 s |              240 |                0–90 |               20 |            1,716 |          454 |

Observations are in `semi-synthetic/`, reference labels in `labels/DL/`, and evaluation truth in `evaluation/`. TANO training uses DL and UL_train observations. UL truth is used for evaluation.

## Main-experiment files

- **TEP** (`tep/ARX`): `semi-synthetic/DL` and `labels/DL` for Modes 1–5 (20 references), `semi-synthetic/UL_train` (15 records), `semi-synthetic/UL_test` (6 R04 records, Modes 1–6), and `evaluation/window_labels/UL_test` (6 records). `evaluation/window_labels/UL_train` is only for optional train-split evaluation. The Mode 6 reference files, `evaluation/pointwise_truth/`, and `UL_unused/` are retained in the directory but are not read by the main experiment.
- **BD** (`bd/processed`): `semi-synthetic/DL` and `labels/DL` (20 references selected by `manifest.json`), `semi-synthetic/UL_train` (75 records), `semi-synthetic/UL_test` (23 records), `evaluation/window_labels/UL_test` (23 records), and `manifest.json`. `evaluation/window_labels/UL_train` is only for optional train-split evaluation; `construction.json` documents the fixed synthetic response. `segments.csv` and `group_split.json` are data-construction metadata (kept in the source archive for rebuilding) and are not included in the processed data used by the main experiment.

## TEP (`tep/ARX`)

Input: reactor pressure XMEAS(7), normalized by `(pressure-2800)/10`. The delay is constant per output window and follows an OU process with `phi = exp(-60/360)`:

```text
zeta[k] = phi*zeta[k-1] + sqrt(1-phi**2)*xi[k]
d[k] = round(25/(1 + exp(-1.1065035257523386*zeta[k])))
s[n] = 0.81*s[n-1] + 0.27*x[max(0,n-d[k])]
y[n] = s[n] + epsilon[n]
```

The response starts from `s[0] = (0.27/0.19)*x[0]` and persists across windows. Gaussian response noise has standard deviation 0.03 in normalized units. The original simulation data can be found at https://github.com/Lichen0102/Multi-mode-Fault-Diagnosis-Datasets-with-TE-process, and the synthetic code can follow the relevant TEP formulas; the experiments use the preprocessed arrays.

The main experiment uses 20 reference observations (four per mode for Modes 1–5), 15 UL_train records in Modes 1–5, and six independent R04 test records (one per mode). Stored files also include four Mode 6 reference observations and three Mode 6 continuous records that are not used by the main experiment. Window `k` uses input `x[100*k:100*k+125]` and output `y[100*k+25:100*k+125]`.

Sources:

- Downs and Vogel, *Computers & Chemical Engineering* (1993), [DOI](https://doi.org/10.1016/0098-1354(93)80018-I).
- Bathelt et al., *IFAC-PapersOnLine* (2015), [DOI](https://doi.org/10.1016/j.ifacol.2015.08.199).
- Liu et al. (2024), *IEEE Transactions on Industrial Informatics*, [DOI](https://doi.org/10.1109/TII.2023.3332112).
- Särkkä and Solin (2019), *Applied Stochastic Differential Equations*, [DOI](https://doi.org/10.1017/9781108186735).
- Zhang et al. (2022), *Journal of Process Control*, [DOI](https://doi.org/10.1016/j.jprocont.2022.04.019).
- [Six-mode TEP dataset](https://github.com/Lichen0102/Multi-mode-Fault-Diagnosis-Datasets-with-TE-process).

## Batch Distillation (`bd/processed`)

The source contains 119 batch-distillation experiments. P701 provides the input, with fixed-seed excitation (amplitude 0.14, dwell 130–260 s). Delay trajectories are constructed from T703 and FT704 using `build_schedule.py` (quantization, adjacent-change cap and boundary rules).

A fixed eleven-stage discrete Erlang response uses `r = 11`, `mu = 11.55 s` and `p = r/(r+mu)`:

```text
q[l] = binomial(l+r-1,r-1)*p**r*(1-p)**l
x_delayed[t] = x[max(0,t-d[k])]
y[t] = sum_l q[l]*x_delayed[t-l]
```

The kernel is truncated at the `1-1e-10` quantile and normalized. Its mode is 10 samples. The first delay and constant input prehistory initialize the causal filter, which is continuous across windows. No response noise is added. See `construction.json` for exact kernel parameters and the source hash.

The main experiment uses the 20 reference windows in `manifest.json` (selection seed 1), 75 training records and 23 valid test records. Run002 has no complete window. `manifest.json` fixes reference order.

### Rebuilding BD data

```bash
python data/bd/processed/build_schedule.py --raw /path/to/raw --out source_bd
python data/bd/processed/build_e10.py --archive /path/to/Batch_Distillation.zip --out rebuilt_bd
```

The first command requires the original sensor, actuator and simulation-configuration ZIP files (prefixes `01_Batch_`, `02_Batch_`, `14_Batch_`). Package its output under `Batch_Distillation/` in the source ZIP before running the second command. The rebuilt data are in `rebuilt_bd/datasets/E10/processed`. Raw files and intermediate archives are not distributed here.

Sources:

- Arweiler et al., *Batch Distillation Data for Developing Machine Learning Anomaly Detection Methods*, *Scientific Data* 13, 513 (2026), [DOI](https://doi.org/10.1038/s41597-026-07124-3).
- Betlem, *Chemical Engineering Science* (2000), [DOI](https://doi.org/10.1016/S0009-2509(99)00584-9).
- Werner et al., [DOI](https://doi.org/10.1016/j.compchemeng.2026.109827).

The sources support the underlying data and schedule; the fixed response is the study's synthetic construction.

## Verification

```bash
python data/verify.py
```
