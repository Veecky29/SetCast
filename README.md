# SetCast

**SetCast** is a permutation-equivariant forecasting model for multivariate time series on variable sensor sets. It treats the active sensors as an unordered set of arbitrary size: a gated set mixer summarizes the active sensor population with symmetric mean and standard-deviation pooling and feeds this context back to each sensor through a zero-initialized, conservatively gated residual update. The model therefore starts from stable channel-independent behavior and introduces cross-sensor collaboration only where it helps, while all parameters are independent of the number and the ordering of sensors.

SetCast pairs this mixer with a compact dual-domain temporal encoder that combines a real FFT (rFFT) branch for global periodicity and a three-level orthonormal Haar wavelet branch for localized changes, followed by a spectral prediction head trained with a joint time-frequency objective.

## Architecture

1. **Normalization.** Each variable is standardized with a standard scaler fitted on the training split. Inside the model, a per-sample, per-channel reversible instance normalization (RevIN) without affine parameters is applied, using `sqrt(var + 1e-5)`, and inverted after decoding.
2. **Dual-domain shared temporal encoder.**
   - Global branch: rFFT of the lookback, keeping the lowest `K_in = max(1, min(512, H // 2 + 1))` bins, followed by a shared linear layer, GELU and dropout (`d = 128`).
   - Local branch: three-level orthonormal Haar transform. The three detail subbands and the coarsest approximation are embedded by shared linear maps, fused, and added to the spectral embedding through a zero-initialized projection.
3. **Permutation-equivariant gated set mixer.** The channel embeddings are summarized by the set mean and set standard deviation across channels. For each channel, `[h_i, mean, std]` produces a residual update and a sigmoid gate. The residual projection is zero-initialized and the gate bias is `-2.0`. The mixing cost is linear in the number of channels, and bypassing the mixer at inference gives an exact attribution of the cross-sensor gain.
4. **Spectral prediction head.** A shared linear layer predicts `K_out = max(1, min(512, L // 2 + 1))` complex coefficients, which are zero-padded and mapped back to the horizon by inverse rFFT, followed by inverse RevIN.
5. **Objective.** `0.5 * MSE(time domain) + 0.5 * MAE(rFFT along the horizon)`, optimized with Adam, global gradient-norm clipping at 1.0, and early stopping on validation MSE.

## Model variants

`train.py --mixer_type` selects the mixer while keeping the encoder, spectral head, loss and training schedule unchanged. All variants build the full SetCast modules first, so for the same seed the encoder and head start from the same initialization.

| `--mixer_type` | Variant | Mixer |
|---|---|---|
| `setcast` (default) | SetCast | Gated residual driven by `[h_i, mean, std]` |
| `nomixer_ci` | NoMixer-CI | Removed and skipped during training and inference, so channels are processed independently |
| `self_only` | Self-only | Same gated residual, driven by `[h_i, h_i, 0]`, without cross-sensor set statistics |
| `star` | STAR | STAR aggregate-redistribute block of SOFTS (stochastic pooling in training, softmax-weighted pooling at inference) as a residual |

## Repository layout

```
SetCast/
├── models/
│   ├── __init__.py
│   └── setcast.py            # SetCast model
├── data/
│   ├── __init__.py
│   └── dataset.py            # dataset loader, chronological splits, train-only scaler, sensor split
├── utils/
│   ├── __init__.py
│   └── common.py             # seeding, loss, training loop, evaluation, lookback selection
├── tests/
│   └── test_setcast.py       # shape, permutation-equivariance and parameter-count checks
├── scripts/
│   ├── download_data.sh      # download the seven benchmark CSV files
│   └── run_all.sh            # run the full experiment suite
├── train.py                  # train and test one (dataset, H, L, seed) configuration
├── run_main.py               # main benchmark with validation-based lookback selection
├── run_ablation.py           # w/o Set Mixer, w/o Haar, MSE-only
├── run_controls.py           # retrained NoMixer-CI and Self-only controls
├── run_sensor_sets.py        # variable sensor-set adaptation
├── run_sensor_sets_comparison.py  # sensor-set comparison across holdout splits: SetCast, STAR, NoMixer-CI
├── run_efficiency.py         # parameters, memory, latency and throughput
├── requirements.txt
└── LICENSE
```

## Setup

```bash
pip install -r requirements.txt
```

A CUDA GPU is recommended. Install the PyTorch build that matches your CUDA version if needed.

## Datasets

Seven public benchmarks are used: ETTh1, ETTh2, ETTm1, ETTm2, Electricity, Exchange and Weather.

| Dataset | Channels | Sampling | Train / validation / test split |
|---|---|---|---|
| ETTh1, ETTh2 | 7 | 1 hour | 12 / 4 / 4 months (6:2:2) |
| ETTm1, ETTm2 | 7 | 15 minutes | 12 / 4 / 4 months (6:2:2) |
| Electricity | 321 | 1 hour | 7:1:2 |
| Exchange | 8 | 1 day | 7:1:2 |
| Weather | 21 | 10 minutes | 7:1:2 |

Download them with

```bash
bash scripts/download_data.sh
```

or place the CSV files manually in this layout:

```
datasets/
├── ETT-small/
│   ├── ETTh1.csv
│   ├── ETTh2.csv
│   ├── ETTm1.csv
│   └── ETTm2.csv
├── electricity/electricity.csv
├── exchange_rate/exchange_rate.csv
└── weather/weather.csv
```

Use another location with `--data_root` or the environment variable `SETCAST_DATA_ROOT`.

## Default configuration

| Hyperparameter | Value |
|---|---|
| Hidden dimension `d` | 128 |
| Spectral bins `k_in`, `k_out` | 512 (capped at the available bins) |
| Haar levels / dropout | 3 / 0.1 |
| Instance normalization | RevIN without affine parameters |
| Batch size / optimizer / learning rate | 32 / Adam / 1e-3 |
| Max epochs / patience | 10 / 3 (validation MSE) |
| Loss weights (time / frequency) | 0.5 / 0.5 |
| Lookback candidates `H` | {96, 336, 512}, selected by validation MSE |
| Horizons `L` | {96, 192, 336, 720} |
| Seeds | 2026, 2027, 2028 |

The same configuration is used for all datasets and horizons.

## Usage

Quick sanity check (CPU is sufficient):

```bash
python tests/test_setcast.py
```

Train and test a single configuration:

```bash
python train.py --data_root ./datasets --dataset ETTh1 --seq_len 96 --pred_len 96 --seed 2026
```

### Main benchmark

Trains all datasets, horizons `L`, lookbacks `H` and seeds (7 x 4 x 3 x 3 = 252 runs), then selects `H` by validation MSE and reports the test MSE and MAE:

```bash
python run_main.py --data_root ./datasets
python run_main.py --summarize_only          # rebuild the summary from existing results
```

Outputs: `results/main/*.json`, `results/main/*.pt`, `results/main/main_selected.csv`.

### Ablation studies

- **w/o Set Mixer**: the mixer is bypassed at inference on the trained full-model checkpoints, using the lookback selected by the full model.
- **w/o Haar**: retrained with the Haar residual branch disabled.
- **MSE-only**: retrained with the time-domain MSE loss only.

```bash
python run_ablation.py --data_root ./datasets
```

By default the retrained variants use seed 2026 on ETTh1, Electricity, Exchange and Weather, and each variant selects its own lookback by validation MSE. Outputs: `results/ablation/ablation_mixer.csv`, `results/ablation/ablation_retrain.csv`.

### Retrained attribution controls

NoMixer-CI and Self-only are retrained from scratch to separate the effect of cross-sensor mixing from the effect of adding a gated residual:

```bash
python run_controls.py --data_root ./datasets
```

By default both controls are trained with seed 2026 on ETTh1, Electricity, Exchange and Weather for every horizon and lookback, and each control selects its own lookback by validation MSE. The comparison with the full SetCast run of the same seed, together with the inference-time bypass of the mixer, is written to `results/controls/controls.csv`. A single control run can also be trained directly:

```bash
python train.py --data_root ./datasets --dataset Weather --seq_len 512 --pred_len 96 --mixer_type nomixer_ci
```

### Variable sensor-set adaptation

On Weather and Electricity, 20% of the sensors are held out before training (17 seen and 4 unseen on Weather, 257 seen and 64 unseen on Electricity). A model trained only on the seen sensors is compared with a model trained on all sensors, without retraining, under:

- zero-shot addition of unseen sensors,
- random channel permutation (maximum absolute forecast difference),
- random sensor dropout of 10%, 25% and 50%,
- sensor replacement of 10% and 25%,
- single-sensor operation.

```bash
python run_sensor_sets.py --data_root ./datasets
```

This trains the seen-sensor subset models (seed 2026) if they are missing and writes `results/sensor_sets/sensor_sets.json`.

### Sensor-set comparison across holdout splits

SetCast, STAR and NoMixer-CI are compared under the dynamic sensor-set protocol on several 20% holdout splits: `s0` is the split of `run_sensor_sets.py`, and on Weather `r1`, `r2` and `r3` are the next disjoint blocks of the same shuffled sensor order, so the four unseen sets do not overlap. Electricity uses `s0`. For every model and split, one model is trained on all sensors and one on the seen sensors, each with its lookback selected by validation MSE. The evaluation covers zero-shot addition of the unseen sensors (unseen-sensor gap and context gain), channel permutation, 50% sensor dropout and 25% sensor replacement on `s0`, and single-sensor operation.

```bash
python run_sensor_sets_comparison.py --data_root ./datasets
```

Checkpoints already produced by `run_main.py`, `run_sensor_sets.py` and `run_controls.py` are reused, and the remaining ones are trained into `results/sensor_sets_comparison/train`. Outputs: `results/sensor_sets_comparison/sensor_sets_comparison.json`, `results/sensor_sets_comparison/sensor_sets_comparison.csv`.

### Deployment efficiency

Parameter count, FP32 model size, single-window inference latency (batch size 1), batch-size-32 inference latency and throughput, peak GPU memory for inference (batch size 1 and 32) and training, and training step time, using the seed-2026 checkpoints at the selected lookback. Every measurement of every configuration runs in its own fresh Python subprocess, so no input tensor, model or GPU memory state carries over from a previous measurement:

```bash
python run_efficiency.py --data_root ./datasets
```

Batch-size-1 CPU inference latency, measured once with a single thread and once with the default thread count:

```bash
python run_efficiency.py --data_root ./datasets --cpu
```

Without trained checkpoints, `--random_weights` profiles randomly initialized models for every lookback in `--lookbacks`. Output: `results/efficiency/efficiency.json`.

### Full suite

```bash
bash scripts/run_all.sh ./datasets
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
