# Experiment log: CNN decoder vs PyMatching

All runs compare the CNN against PyMatching on the **same test samples**.
"Gap" = how many more mistakes the CNN made than PyMatching, summed over all noise levels
(negative = CNN better). Error rates are logical error rates in % (lower is better).

---

## Dataset v1 (distance 3)

| Property | Value |
|---|---|
| File | `data_d3.npz` (made by `02_generate_data.py`) |
| Code | rotated surface code, `memory_z`, distance 3, 3 rounds |
| Noise model | uniform depolarizing, same *p* for gates, idling, measurement and reset |
| Noise levels | 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5 % |
| Training samples | 200,000 (25,000 per noise level), split 180,000 train / 20,000 validation |
| Test samples | 80,000 (10,000 per noise level), seeds 2000–2007, never used in training |
| Input shape | 4 frames x 4 x 4 |
| Label = 1 (raw flip) | 13.5 % overall |

### Runs on dataset v1

All runs: 3 conv layers, kernel 3x3, Adam, learning rate 1e-3, 10 epochs, one training run each (seed 0).
Speed = CNN time per sample, batched on CPU. PyMatching: about 0.36 us per sample.

| # | Date | Filters | Batch | Weights | Val. acc. (epoch 10) | Mean CNN error | Gap to PyMatching | CNN speed | Result files |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2026-12-06 | 64 | 256 | 207,553 | 95.79 % | 4.45 % | +7.0 % | 22 us | `results_d3.csv` |
| 2 | 2026-12-06 | 16 | 256 | 38,257 | 95.57 % | 4.59 % | +10.2 % | 4.0 us | `results_d3_L3_F16_B256_E10.csv` |
| 3 | 2026-12-06 | 16 | 64 | 38,257 | 95.75 % | 4.37 % | +5.0 % | 4.2 us | `results_d3_L3_F16_B64_E10.csv` |
| 4 | 2026-12-06 | 64 | 64 | 207,553 | 95.91 % | 4.26 % | +2.4 % | 21 us | `results_d3_L3_F64_B64_E10.csv` |
| 5 | 2026-12-06 | **32** | **64** | **85,473** | **96.04 %** | **4.17 %** | **+0.3 %** | **8.6 us** | `results_d3_L3_F32_B64_E10.csv` |
| 6 | 2026-12-06 | 64 | 32 | 207,553 | 95.90 % | 4.33 % | +4.0 % | 21 us | `results_d3_L3_F64_B32_E10.csv` |
| 7 | 2026-12-06 | 32 | 32 | 85,473 | 95.74 % | 4.29 % | +3.0 % | 8.7 us | `results_d3_L3_F32_B32_E10.csv` |

Run 1 was made before output files were named after their settings; its model file is `cnn_d3.pt`.

### Error rate per noise level (%)

| Noise *p* | 0.1 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | 1.2 | 1.5 |
|---|---|---|---|---|---|---|---|---|
| **PyMatching** | 0.15 | 0.27 | 0.98 | 2.47 | 3.85 | 5.89 | 7.90 | 11.78 |
| Run 1 (F64, B256) | 0.14 | 0.35 | 1.05 | 2.48 | 4.37 | 6.34 | 8.73 | 12.17 |
| Run 2 (F16, B256) | 0.16 | 0.34 | 1.11 | 2.64 | 4.36 | 6.66 | 8.76 | 12.67 |
| Run 3 (F16, B64) | 0.16 | 0.33 | 1.06 | 2.42 | 4.23 | 6.16 | 8.35 | 12.24 |
| Run 4 (F64, B64) | 0.15 | 0.28 | 0.99 | 2.29 | 4.10 | 6.33 | 8.03 | 11.91 |
| Run 5 (F32, B64) | 0.15 | 0.34 | 1.05 | 2.41 | 4.10 | 6.00 | 7.83 | 11.52 |
| Run 6 (F64, B32) | 0.16 | 0.34 | 1.05 | 2.37 | 4.10 | 6.33 | 8.40 | 11.88 |
| Run 7 (F32, B32) | 0.16 | 0.30 | 1.13 | 2.29 | 4.14 | 6.14 | 8.23 | 11.89 |

### Findings on dataset v1

- Batch size 64 works best; 256 is clearly worse, 32 brings no further gain.
- 32 filters gives the best result (run 5), essentially tied with PyMatching (+0.3 %).
  64 filters overfits slightly on this tiny grid; 16 filters loses accuracy but is 5x faster.
- Each setup was trained once. Gaps of 1–3 % between runs may be random variation:
  repeat the best setups with several seeds before drawing final conclusions.
- At 0.1 % noise each decoder makes only about 15 mistakes per 10,000 test samples,
  so differences at that noise level are not meaningful.

---

## Dataset v2 (distance 3)

5x more training data than v1. The test set is **identical** to v1 (checked: same samples, same labels),
so v2 results can be compared directly with the v1 table above.

| Property | Value |
|---|---|
| File | `data_d3_v2.npz`, made with `python 02_generate_data.py 3 125000 v2` |
| Code, noise model, noise levels | same as v1 |
| Training samples | 1,000,000 (125,000 per noise level), split 900,000 train / 100,000 validation |
| Test samples | 80,000, identical to v1 |
| Input shape | 4 frames x 4 x 4 |
| Label = 1 (raw flip) | 13.5 % overall |

Train on it with `DATASET=v2`, e.g. `DATASET=v2 FILTERS=32 BATCH_SIZE=64 python 04_train.py 3 10`.
Output files get a `_v2` suffix, e.g. `results_d3_L3_F32_B64_E10_v2.csv`.

### Runs on dataset v2

The three best setups from v1 (runs 4, 5, 7), retrained on v2. Same settings otherwise:
3 conv layers, Adam, learning rate 1e-3, 10 epochs, one training run each (seed 0).

| # | Date | Filters | Batch | Weights | Val. acc. (epoch 10) | Mean CNN error | Gap to PyMatching | CNN speed | Result files |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 2026-12-06 | 32 | 64 | 85,473 | 96.05 % | 3.91 % | **−6.1 %** | 11.8 us | `results_d3_L3_F32_B64_E10_v2.csv` |
| 9 | 2026-12-06 | 64 | 64 | 207,553 | 96.01 % | 3.98 % | **−4.4 %** | 20 us | `results_d3_L3_F64_B64_E10_v2.csv` |
| 10 | 2026-12-06 | 32 | 32 | 85,473 | 96.10 % | 3.89 % | **−6.5 %** | 9.0 us | `results_d3_L3_F32_B32_E10_v2.csv` |

### Error rate per noise level (%)

| Noise *p* | 0.1 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | 1.2 | 1.5 |
|---|---|---|---|---|---|---|---|---|
| **PyMatching** | 0.15 | 0.27 | 0.98 | 2.47 | 3.85 | 5.89 | 7.90 | 11.78 |
| Run 8 (F32, B64) | 0.13 | 0.29 | 0.85 | 2.30 | 3.60 | 5.54 | 7.46 | 11.09 |
| Run 9 (F64, B64) | 0.09 | 0.28 | 0.89 | 2.32 | 3.52 | 5.56 | 7.49 | 11.68 |
| Run 10 (F32, B32) | 0.14 | 0.27 | 0.90 | 2.21 | 3.61 | 5.57 | 7.39 | 11.05 |

### Findings on dataset v2

- **All three CNNs now beat PyMatching**, making 4–6.5 % fewer mistakes overall.
  On v1 the best setup was 0.3 % behind. More training data was the decisive change.
- The CNN wins at every noise level from 0.4 % to 1.5 %; at 0.2 % it ties or is slightly behind.
  At 0.1 % differences are a handful of mistakes per 10,000 samples, so they are not meaningful.
- 32 filters is again better than 64. Batch 32 and 64 now perform the same (−6.5 % vs −6.1 %),
  so the batch-32 advantage over 64 seen in v1 has disappeared with more data.
- With 5x more data the same validation accuracy is reached after 1–2 epochs instead of 6–10.
- Still one training run per setup: repeat runs 8 and 10 with different seeds before reporting final numbers.
- PyMatching stays about 25–50x faster per sample (0.4 us vs 9–20 us on CPU).

---

## Dataset d5 v2 (distance 5)

| Property | Value |
|---|---|
| File | `data_d5_v2.npz` (13 MB), made with `python 02_generate_data.py 5 125000 v2` |
| Code | rotated surface code, `memory_z`, distance 5, 5 rounds; noise model and levels as for distance 3 |
| Training samples | 1,000,000 (125,000 per noise level), split 900,000 train / 100,000 validation |
| Test samples | 80,000, identical to the test set in `data_d5.npz` (checked) |
| Input shape | 6 frames x 6 x 6 |
| Label = 1 (raw flip) | 26.3 % overall |

### Runs on d5 v2

Planned: the top 4 setups from distance 3 (F32/B64, F32/B32, F64/B64, F64/B32), 10 epochs each, on CPU (2 cores).
Only the first finished; the second was stopped at epoch 4 when training was paused to move to a faster machine.

| # | Date | Filters | Batch | Weights | Val. acc. (epoch 10) | Mean CNN error | Gap to PyMatching | CNN speed | Result files |
|---|---|---|---|---|---|---|---|---|---|
| 11 | 2026-12-07 | 32 | 64 | 167,969 | 91.22 % | 8.70 % | **+44.4 %** | 17 us | `results_d5_L3_F32_B64_E10_v2.csv` |
| 12 | 2026-12-07 | 32 | 32 | 167,969 | 90.96 % at epoch 4 (stopped) | — | — | — | none |

PyMatching on distance 5: about 3.5 us per sample, mean error 6.02 %.

### Error rate per noise level (%)

| Noise *p* | 0.1 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | 1.2 | 1.5 |
|---|---|---|---|---|---|---|---|---|
| **PyMatching** | 0.00 | 0.09 | 0.65 | 2.28 | 4.81 | 7.94 | 12.31 | 20.12 |
| Run 11 (F32, B64) | 0.02 | 0.25 | 1.36 | 3.81 | 7.85 | 12.83 | 17.69 | 25.80 |

### Findings on distance 5

- PyMatching wins clearly at every noise level; the CNN makes 1.3–2.8x as many mistakes.
- The CNN on 5x5 is **worse than the CNN on 3x3** at low noise (1.36 % vs 0.85 % at p = 0.4 %).
  A good decoder should improve on a bigger grid below threshold, so the CNN is not yet using the extra protection.
- Undertrained: training loss was still falling (0.169) and validation accuracy still rising at epoch 10
  (87.96 % → 91.22 %), unlike distance 3 where it levelled off after 2–4 epochs.
- Ideas to try next: more epochs (20–30), more conv layers (`CONV_LAYERS=5`, so the receptive field
  covers the whole 6x6 grid comfortably), more filters, more data (e.g. 5M samples), learning-rate decay.


### Runs 13–18: bigger models and new training settings on d5 v2 (GPU, 2026-12-07)

Trained on the rented RTX 3090 GPU (vast.ai), all six at the same time. Batch 1024 (not 64: on the GPU a step costs
the same for 64 or 1024 samples, so batch 1024 is ~15x faster per epoch), learning rate with a short warm-up and
cosine decay (`SCHEDULE=cosine`), 60 epochs planned. PyMatching on the same 100k validation samples: 93.79 %.

| # | Filters x layers | LR | Epochs done | Best val. acc. (epoch) | Val. acc. at last epoch | Test gap to PyMatching |
|---|---|---|---|---|---|---|
| 13 | 32 x 3 | 0.003 | 60 | 91.27 % (15) | 90.04 % | **+63.1 %** (last epoch) |
| 14 | 64 x 3 | 0.003 | 60 | 91.77 % (10) | 90.48 % | **+54.0 %** (last epoch) |
| 15 | 64 x 5 | 0.003 | 40, stopped | 92.86 % (9) | 91.98 % | — |
| 16 | 64 x 5 | 0.001 | 41, stopped | 92.75 % (10) | 91.48 % | — |
| 17 | 128 x 5 | 0.003 | 15, stopped | 92.93 % (5) | 92.43 % | — |
| 18 | 128 x 7 | 0.003 | 10, stopped | 93.19 % (8) | 92.98 % | — |

Findings:
- **Strong overfitting on 900k training samples:** validation accuracy peaks after 5–15 epochs and then falls while
  training loss keeps dropping. Runs 13 and 14 ended worse than run 11 because the last-epoch weights were saved.
- **Deeper models are much better:** 5–7 conv layers reach 92.7–93.2 %, 3 layers only 91.3–91.8 %.
  3 layers of 3x3 convs see only a 7x7 patch, too little to connect alarms across the 6x6 grid.
- Batch 1024 + cosine schedule vs batch 64 + constant LR (run 13 vs run 11, same 32 x 3 model): best validation
  91.27 % vs 91.22 %, so the batch-size change itself neither helped nor hurt.
- Runs 15–18 were stopped early (lesson already clear); fixes: keep the best epoch (`KEEP_BEST=1`) and more data (v3).

---

## Dataset d5 v3 (distance 5)

| Property | Value |
|---|---|
| File | `data_d5_v3.npz` (62 MB), made with `python 02_generate_data.py 5 625000 v3` on the GPU server (x86 Linux) |
| Code, noise model, noise levels | same as d5 v2 |
| Training samples | 5,000,000 (625,000 per noise level), split 4,500,000 train / 500,000 validation |
| Test samples | 80,000, identical to d5 v1/v2 (checked) |
| Label = 1 (raw flip) | 26.2 % train, 26.4 % test |

### Runs 19–23 on d5 v3 (GPU, 2026-12-07)

All: 20 epochs, cosine schedule, `KEEP_BEST=1` (weights of the best-validation epoch are kept), one training run each
(seed 0), five runs trained at the same time on one RTX 3090 (so training times are slower than a run alone).
PyMatching on the same 500k validation samples: 93.93 %. Speeds measured afterwards on the user's Mac with
`05_compare_runs.py`: one sample = CPU, 1 thread; batched = 16,384 samples on the Mac GPU (mps).
PyMatching on the Mac: one sample 2.7 us, batched 3.1 us.

| # | Filters x layers | Weights | Batch | LR | Best epoch | Best val. acc. | Test CNN error | Gap to PyMatching | Train time | 1 sample | Batched | Result files |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 19 | 32 x 3 | 167,969 | 1024 | 0.003 | 17 | 93.48 % | 6.43 % | +6.7 % | 9 min | 59 us | 1.0 us | `results_d5_L3_F32_B1024_E20_v3_LR0.003_cosine_best.csv` |
| 20 | 64 x 5 | 446,401 | 1024 | 0.003 | 13 | 94.11 % | 6.01 % | −0.2 % | 20 min | 162 us | 4.6 us | `results_d5_L5_F64_B1024_E20_v3_LR0.003_cosine_best.csv` |
| 21 | 128 x 5 | 1,187,457 | 1024 | 0.003 | 10 | 94.12 % | 5.90 % | **−2.0 %** | 42 min | 281 us | 14 us | `results_d5_L5_F128_B1024_E20_v3_LR0.003_cosine_best.csv` |
| 22 | **128 x 7** | 1,482,625 | 1024 | 0.003 | 10 | **94.24 %** | **5.78 %** | **−4.1 %** | 49 min | 409 us | 21 us | `results_d5_L7_F128_B1024_E20_v3_LR0.003_cosine_best.csv` |
| 23 | 64 x 5 | 446,401 | **64** | 0.001 | 18 | 94.12 % | 5.92 % | **−1.8 %** | 59 min | 155 us | 4.6 us | `results_d5_L5_F64_B64_E20_v3_cosine_best.csv` |
| — | **PyMatching** | — | — | — | — | 93.93 % | 6.02 % | 0 (reference) | none | **2.7 us** | 3.1 us | |

PyMatching's "batched" mode (`decode_batch`) is not parallel: its C++ code still decodes the samples one after another
on one CPU core, each as its own matching problem; it only saves the Python call per sample. So its batched and
one-sample times are about the same (~3 us). Its one-sample time above was measured by repeating one sample (which may
have few alarms); the batched time covers all 10,000 samples at p = 1 %, and matching takes longer when there are
more alarms. Splitting the samples over several CPU cores would raise PyMatching's throughput (not tried yet).

### Error rate per noise level (%)

| Noise *p* | 0.1 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | 1.2 | 1.5 |
|---|---|---|---|---|---|---|---|---|
| **PyMatching** | 0.00 | 0.09 | 0.65 | 2.28 | 4.81 | 7.94 | 12.31 | 20.12 |
| Run 11 (32 x 3, v2) | 0.02 | 0.25 | 1.36 | 3.81 | 7.85 | 12.83 | 17.69 | 25.80 |
| Run 19 (32 x 3) | 0.00 | 0.11 | 0.75 | 2.26 | 5.35 | 8.72 | 13.13 | 21.11 |
| Run 20 (64 x 5, B1024) | 0.00 | 0.11 | 0.64 | 2.26 | 4.72 | 8.03 | 12.40 | 19.94 |
| Run 21 (128 x 5) | 0.01 | 0.12 | 0.71 | 2.23 | 4.52 | 7.53 | 12.39 | 19.72 |
| Run 22 (128 x 7) | 0.00 | 0.12 | 0.62 | 2.00 | 4.52 | 7.57 | 12.11 | 19.26 |
| Run 23 (64 x 5, B64) | 0.00 | 0.10 | 0.67 | 2.19 | 4.35 | 7.67 | 12.29 | 20.08 |

### Findings on d5 v3

- **The CNN now beats PyMatching on distance 5.** Best: run 22 (128 x 7), 4.1 % fewer mistakes; it wins at every
  noise level from 0.4 % to 1.5 %. Four of five setups beat or tie PyMatching. Run 11 was +44 %.
- **More data was again the decisive change** (as on distance 3): the same 32 x 3 model went from +44 % (1M) to +6.7 % (5M).
  Deeper/wider models then turned the remaining gap into a win.
- **Bigger is more accurate but slower:** one-sample time grows from 59 us (32 x 3) to 409 us (128 x 7), vs 2.7 us
  for PyMatching. Accuracy vs speed is a real trade-off (see "Decoding speed" below).
- **Batch 64 vs 1024** (runs 23 vs 20, same 64 x 5 model): −1.8 % vs −0.2 %, so batch 64 is slightly better here,
  but takes 3x longer to train. The difference is small enough to be random variation (one run each).
- The validation gap looks larger than the test gap (run 20: −3.0 % vs −0.2 %): the validation set picks the best
  epoch (slightly optimistic), and the test set is smaller (80k), so test numbers vary more by chance.
  At 0.1–0.2 % noise there are only 0–12 mistakes per 10,000 samples: differences there are not meaningful.
- Overfitting still appears with the big models: runs 21 and 22 peaked at epoch 10 of 20. Even more data (or
  regularization) may help them further.
- Single training run per setup: repeat runs 21, 22 and 23 with 2–3 seeds before final conclusions.

---

## Classical baselines (2026-12-08, `09_baselines.py`)

Same datasets and the **same 80,000-sample test set** as all CNN runs: d3 = `data_d3_v2.npz` (1M training samples),
d5 = 1M random samples of `data_d5_v3.npz` (random forests get slow and memory-hungry on more). Input = the flattened
alarm image (d3: 64 bits, d5: 216 bits). scikit-learn, trained on the Mac CPU (10 cores). One-sample time = one
`predict` call on 1 sample, 1 thread. Results: `results/baselines_d3.csv`, `results/baselines_d5.csv`.

| Model | d3 error | d5 error | d3 train | d5 train | One sample (d3 / d5) |
|---|---|---|---|---|---|
| Most frequent class ("not flipped") | 13.54 % | 26.36 % | 0 s | 0 s | 0.5 / 0.4 us |
| Logistic regression | 14.21 % | 26.57 % | 0.5 s | 1.3 s | 36 / 39 us |
| Random forest, 100 trees, depth 12 | 10.58 % | 26.36 % | 10 s | 19 s | 1,666 / 1,689 us |
| Random forest, 100 trees, full depth (leaf ≥ 2) | 4.55 % | 20.07 % | 14 s | 40 s | 1,722 / 1,739 us |
| PyMatching | 4.16 % | 6.02 % | — | — | 1.8 / 2.7 us |
| Best CNN (d3 run 10, d5 run 22) | **3.89 %** | **5.78 %** | ~10 min / 49 min | | 46 / 409 us |

Error rate per noise level (%):

| Model | 0.1 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | 1.2 | 1.5 |
|---|---|---|---|---|---|---|---|---|
| d3 logistic regression | 2.20 | 4.97 | 8.23 | 13.08 | 16.41 | 19.42 | 22.49 | 26.86 |
| d3 random forest, full depth | 0.11 | 0.28 | 0.95 | 2.65 | 4.07 | 6.45 | 8.76 | 13.11 |
| d3 PyMatching | 0.15 | 0.27 | 0.98 | 2.47 | 3.85 | 5.89 | 7.90 | 11.78 |
| d5 logistic regression | 5.42 | 10.78 | 19.44 | 25.90 | 32.74 | 35.83 | 38.99 | 43.45 |
| d5 random forest, full depth | 0.71 | 2.85 | 9.65 | 17.00 | 24.95 | 30.56 | 34.46 | 40.38 |
| d5 PyMatching | 0.00 | 0.09 | 0.65 | 2.28 | 4.81 | 7.94 | 12.31 | 20.12 |

Findings:
- **Logistic regression is no better than always answering "not flipped"** (even slightly worse: it minimises log-loss,
  not mistakes). Decoding depends on *combinations* of alarms (which alarms pair up into an error chain), an XOR-like
  structure a linear model cannot represent.
- **Random forest:** reasonable at d3 (4.55 %, +9 % vs PyMatching): with 64 input bits deep trees can almost memorise
  the common patterns. At d5 it collapses (20.07 %, 3.3x PyMatching): far too many combinations, and trees cannot reuse
  a pattern learned at one grid position at another. Shallow trees (depth 12) learn almost nothing at d5.
- **The CNN is needed:** convolutions recognise the same local alarm pattern anywhere on the grid (weight sharing),
  which is exactly what the problem requires. Only the CNN beats PyMatching.
- Random forests are also slow per sample in scikit-learn (~1.7 ms, mostly library overhead).

### Final comparison table (format of the course guidelines)

Same metric (logical error rate = 1 − accuracy) and same 80,000-sample test set for every row.

| # | Approach | What changed | Distance 3 error | Distance 5 error | Gap to PyMatching (d3 / d5) | Selected |
|---|---|---|---|---|---|---|
| 1 | Most frequent class | always answers "not flipped" | 13.54 % | 26.36 % | +226 % / +338 % | |
| 2 | Logistic regression | linear model on the flattened alarm image | 14.21 % | 26.57 % | +241 % / +341 % | |
| 3 | Random forest, depth 12 | 100 trees, max depth 12 | 10.58 % | 26.36 % | +154 % / +338 % | |
| 4 | Random forest, full depth | 100 trees, leaves ≥ 2 samples | 4.55 % | 20.07 % | +9.3 % / +233 % | |
| 5 | PyMatching (reference, not ML) | minimum-weight perfect matching | 4.16 % | 6.02 % | 0 / 0 | |
| 6 | CNN (own), first try | 3 layers, 200k (d3) / 1M (d5) samples | 4.17 % (run 5) | 8.70 % (run 11) | +0.3 % / +44 % | |
| 7 | **CNN (own), final** | **more data (1M / 5M), deeper (d5: 128 x 7), cosine LR, best epoch** | **3.89 %** (run 10) | **5.78 %** (run 22) | **−6.5 % / −4.1 %** | ✔ |

**Why the final CNN:** it is the only model that beats PyMatching (−6.5 % at d3, −4.1 % at d5), and on Google's real
hardware (separate experiment, −17.2 % at d3 with 13 rounds). Trade-off accepted: one sample takes 46–409 us vs
PyMatching's ~3 us, so it suits offline decoding (or GPU batches), not real-time correction.

---

## Google's real hardware data (2026-12-07)

Data: Zenodo record 13273331, `google_105Q_surface_code_d3_d5_d7.zip` (5.7 GB; Willow chip, "Quantum error correction
below the surface code threshold"). Patches: distance 3 (9 places on the chip), 5 (4), 7 (1); bases X and Z;
rounds 1, 10, 13, 30, 50, ..., 250; 50,000 real shots per experiment. Each experiment folder has the ideal and the
SI1000-noisy stim circuit, real detection events, real observable flips, and predictions of Google's own decoders
(correlated matching, Harmony = ensemble of 51 matching decoders; each with SI1000 or RL-optimized prior).
Downloaded so far (only the needed files, via HTTP range requests) into `data/google/google_105Q_surface_code_d3_d5_d7/`:
r01 for all d3 and d5 patches (X, Z); r10 and r13 for all d3 patches (X, Z).

Facts found:
- **Rounds ≠ distance.** Distance = grid size (d3: 9 data + 8 check qubits); rounds = how many times the checks repeat.
  Our own runs always used rounds = distance (3 or 5); Google has no 3- or 5-round experiments.
- The real chip is about **3–3.5x noisier** than Google's SI1000 circuit file (alarm density d3 r13: real 0.066,
  file 0.026; scaled x3.5: 0.063). Even at matched alarm density PyMatching is worse on real data (11.8 %) than on
  the simulation (7.5 %): real hardware has extra noise (leakage, correlated errors) that the simulation misses.
- Google's grid is turned 45 degrees: map each detector to its check qubit (x, y), then u = x + y, v = x − y.
  Final-round detectors list several (x, y, t) triples; the check-qubit triple gives the position.
- Real-data PyMatching (SI1000 prior), Z basis: d3 r01 0.64 %, d3 r13 11.98 %, d5 r13 6.07 %, d7 r13 4.01 %
  (one patch each); Google Harmony (RL prior): 0.69 %, 9.54 %, 3.06 %, 1.63 %.

### Step 7: our OLD models on real 1-round data (`07_google_r01.py`, `results/google_r01.csv`)

Our models expect d rounds, so only r01 fits: its alarms go into the first and last time frame, middle frames empty.
Orientation (8 rotations/mirrors) chosen with simulated shots of Google's circuit, never with real data.
All 26 experiments (d3: 9 patches x X/Z = 900k shots, d5: 4 x X/Z = 400k shots):

| Decoder | d3 real | d5 real | d3 on Google-circuit simulation | d5 on simulation |
|---|---|---|---|---|
| Google correlated matching / Harmony | 0.61 % | 0.21 % | — | — |
| **PyMatching (SI1000)** | **0.62 %** | **0.22 %** | 0.20 % | 0.04 % |
| Our CNN d3 run 10 (32 x 3) | 1.39 % | — | 1.00 % | — |
| Our CNN d5 run 23 (64 x 5) | — | 1.10 % | — | 0.45 % |
| Our CNN d5 run 22 (128 x 7) | — | 1.23 % | — | 0.51 % |

- PyMatching wins in **every one of the 26 experiments** (CNN 1.4–8.6x more mistakes).
- The CNN already loses on clean simulation of Google's circuit → main cause is the **mismatch with our training**
  (different circuit, layout, noise model, and a 1-round pattern it never saw), not the real noise.
  A CNN only works on the kind of data it was trained on; PyMatching is rebuilt from each circuit's noise model.

### Step 8: NEW CNNs trained on Google's own circuit (`08_google_train.py`, `results/google/*.csv`)

Per patch: 3.75M simulated samples from that patch's `circuit_noisy_si1000.stim` with noise x2, 2.5, 3, 3.5, 4, 4.5
(625k each); input (rounds + 1) frames x 4 x 4; batch 1024, LR 0.003 cosine, keep-best epoch. Then the 50,000 real shots
are split in half (fixed seed 12345): fine-tune on the first half (22.5k train / 2.5k val, LR 1e-4, 30 epochs,
keep-best), and **test every decoder on the second half (25,000 real shots), never seen by the CNN**.
Z basis only so far. One training run per setup.

**1 round, all 9 d3 patches (CNN 32 x 3, 10 epochs), mean error on the real test halves:**

| Decoder | Mean error |
|---|---|
| Lookup table from the real training half (256 patterns; ~optimal) | 0.461 % |
| **Our CNN, fine-tuned on real** | **0.465 %** |
| Google correlated matching / Harmony (SI1000 prior) | 0.468 % |
| Our CNN, simulation only | 0.484 % |
| Google correlated matching / Harmony (RL prior) | 0.486 % |
| PyMatching (SI1000) | 0.490 % |

All decoders are within ~0.03 percentage points (a handful of mistakes per patch): with 8 alarm bits there is
nothing left to win. 1 round is only a sanity check; the new CNN now ties/beats PyMatching (old model: 2.2x worse).

**13 rounds, pilot on patch d3_at_q6_7 (Z), 20 epochs, real test half (25,000 shots):**

| Decoder | Weights | Error | Mistakes | vs PyMatching |
|---|---|---|---|---|
| Google Harmony (SI1000 prior) | — | 9.97 % | 2,492 | −18 % |
| **Our CNN 128 x 7, fine-tuned** | 1.16 M | **10.86 %** | 2,714 | **−11.0 %** |
| Our CNN 128 x 5, fine-tuned | 869 k | 10.99 % | 2,748 | −9.8 % |
| Our CNN 64 x 5, fine-tuned | 287 k | 11.47 % | 2,868 | −5.9 % |
| Our CNN 32 x 3, fine-tuned | 88 k | 12.18 % | 3,044 | −0.1 % (tie) |
| PyMatching (SI1000) | — | 12.19 % | 3,048 | reference |

- **The CNN beats PyMatching on real Google data** once it is trained on Google's circuit with the right number of
  rounds; bigger models are better (as on our own d5 data). Best CNN closes more than half of the gap to Harmony.
- Fine-tuning on 22.5k real shots helps only a little (8–27 fewer mistakes); simulation-only CNNs already win.
- 128 x 7 peaked at **epoch 7 of 20** (validation 94.01 % → 93.28 % at epoch 20): overfitting, so 8 epochs are enough.
- Only one patch so far: must be confirmed on all 9 patches (job stopped, see "Resume here" in CLAUDE.md).
- Caveat: Google tuned its RL-optimized prior on 13-round data, so its RL-prior decoders have a home advantage at r13.

**13 rounds, ALL 9 d3 patches (Z), 2026-12-08:** CNN 128 x 7, 8 epochs, bf16 (`AMP=1`), 3.75M simulated samples per
patch, fine-tuned on 22.5k real shots; each decoder tested on the same 25,000 real test shots per patch (225,000 total).
Training ~13 min per model (9 in parallel on one RTX 3090, ~99 s/epoch). Best simulation epoch 5–6 of 8.

| Patch | CNN sim only | **CNN fine-tuned** | PyMatching | CNN vs PyMatching | Google corr. matching (SI1000) | Google Harmony (SI1000) | Google Harmony (RL prior) |
|---|---|---|---|---|---|---|---|
| d3_at_q10_7 | 8.98 % | **8.29 %** | 10.53 % | −21.3 % | 8.18 % | 7.45 % | 6.88 % |
| d3_at_q2_7 | 7.70 % | **7.53 %** | 9.26 % | −18.6 % | 7.73 % | 7.06 % | 6.42 % |
| d3_at_q4_5 | 7.46 % | **7.42 %** | 8.96 % | −17.1 % | 7.91 % | 7.04 % | 6.56 % |
| d3_at_q4_9 | 8.57 % | **8.58 %** | 10.03 % | −14.4 % | 8.53 % | 7.80 % | 7.57 % |
| d3_at_q6_11 | 9.77 % | **9.65 %** | 11.68 % | −17.4 % | 9.64 % | 8.94 % | 8.56 % |
| d3_at_q6_3 | 7.59 % | **7.40 %** | 10.02 % | −26.1 % | 7.62 % | 6.86 % | 6.27 % |
| d3_at_q6_7 | 10.94 % | **10.92 %** | 12.19 % | −10.4 % | 10.88 % | 9.97 % | 9.67 % |
| d3_at_q8_5 | 6.85 % | **6.75 %** | 8.70 % | −22.4 % | 7.01 % | 6.23 % | 6.35 % |
| d3_at_q8_9 | 13.07 % | **12.97 %** | 14.64 % | −11.4 % | 12.49 % | 11.35 % | 10.50 % |
| **Mean (9 patches)** | 8.99 % | **8.84 %** | 10.67 % | **−17.2 %** | 8.89 % | 8.08 % | 7.64 % |

Mean gap to PyMatching: CNN sim only −15.7 %, CNN fine-tuned −17.2 %, Google correlated matching −16.7 %,
Harmony (SI1000) −24.3 %, Harmony (RL prior) −28.3 %.

- **The CNN beats PyMatching on every one of the 9 patches** of the real chip (−10 % to −26 %).
- It is **on par with Google's correlated matching decoder** (8.84 % vs 8.89 % mean; CNN better on 4 of 9 patches).
  Google's Harmony (ensemble of 51 matching decoders) is still clearly better.
- Fine-tuning on real data helps a little (−15.7 % → −17.2 %); most of the gain comes from training on the right
  circuit with the right number of rounds.
- The d3_at_q6_7 result (10.92 %) matches the 20-epoch fp32 pilot (10.86 %): 8 epochs + bf16 lose nothing.
- Three patches (q10_7, q6_11, q8_9) reach only ~90.4 % validation accuracy on simulation vs ~94 % for the others:
  their circuit files differ (not yet checked why); on real data they behave like the rest.
- One training run per patch (seed 0).

**What Google's decoders are (none of them is a neural network):**

| Decoder | Type |
|---|---|
| PyMatching | one minimum-weight perfect matching decoder (open source) |
| Google correlated matching | one matching decoder that also uses X–Z correlations (e.g. Y errors), two-step re-weighting |
| Google Harmony | ensemble of 51 correlated matching decoders with slightly different noise-model settings, answers combined (Shutty et al. 2024, arXiv:2401.12434) |
| Our CNN | the only neural-network decoder in this comparison |

Google's neural decoder AlphaQubit (DeepMind, Nature 2024; transformer + recurrent) is not part of this dataset,
so it cannot be compared directly. Fair summary: **a simple CNN trained on simulated data of Google's circuit
beats PyMatching and matches Google's correlated matching decoder on real hardware, but is not yet as good as an
ensemble of 51 matching decoders.**

---

## Notes on measurements

- From 2026-12-07, files live in folders: datasets in `data/`, models in `weights/`, result CSV/PNG files in `results/`.
  File names in the tables above are unchanged.
- From 2026-12-07, PyMatching decodes the raw alarms read back from the stored test images instead of re-sampling
  them with stim (re-sampling gives different samples on a different machine type). Same samples, same numbers:
  checked against runs 8 and 11 at every noise level.
- From 2026-12-07, `04_train.py` can run on a GPU (`cuda` or Apple `mps`, picked automatically) and predicts the
  test set in chunks of 16,384. CPU results are unchanged: re-running run 5 reproduced its error rates exactly.
- The CNN speed column for runs 1–11 was measured as one big batch on 2 CPU cores. The chunked prediction
  measures lower times (run 5 re-measured: 3.2 us instead of 8.6 us). Speeds from different machines or
  devices are not comparable; compare speeds only within one machine.

---

## Decoding speed: one sample vs big batch

Two different speeds, answering two different questions:

| Speed | What it measures | What it matters for |
|---|---|---|
| **One sample** (latency) | Time for the decoder to answer a single sample on its own | **Real-time error correction**: a qubit waits for its answer; hardware needs about 1 us per round |
| **Big batch** (throughput) | Many samples (here 16,384) decoded in one call; total time divided by the number of samples | **Offline analysis** of recorded experiments (like our test sets) |

A big batch is like many logical qubits (or many time windows) sending their alarms to a GPU together and getting
all answers back at once. The catch: **everyone waits for the whole batch**. 16,384 samples x 1 us = about 16 ms
before any qubit gets its answer, far too slow for real-time correction. Batching improves throughput, not latency.

### Measured on the user's Mac (Apple Silicon), 2026-12-07, distance 5

Model: 32 filters x 3 conv layers (168k weights), weights of the 5M-data run
(`cnn_d5_L3_F32_B1024_E20_v3_LR0.003_cosine_best.pt`). PyMatching on the same test samples (p = 1 %).

| Decoder | One sample | Big batch (per sample) |
|---|---|---|
| CNN, CPU 1 thread | **57.9 us** | 13.75 us |
| CNN, CPU 4 threads | 75.3 us | — |
| CNN, Mac GPU (mps) | 302 us | **1.02 us** |
| **PyMatching** (CPU) | **2.9 us** | 3.27 us |

- One sample: PyMatching is about **20x faster** than the CNN. For the CNN the best is the CPU with 1 thread:
  more threads cost more than they save on such a small job, and the GPU is slowest because moving one sample
  to the GPU and back costs far more than the computation.
- Big batch: the CNN on the GPU is about 3x faster per sample than PyMatching.
- Better training does not change speed: run 11 (same model size) also took about 58 us per sample.
  Bigger models (more filters or layers) are more accurate but slower per sample.
- Neither decoder reaches the ~1 us real-time budget in Python on a laptop.
- The "CNN speed" column in the run tables above is big-batch speed, not one-sample speed.
- `05_compare_runs.py` measures both speeds for every saved model of a distance on the current machine.

### Big batches on the RTX 3090 GPU (2026-12-07, distance 5)

Measured with `06_gpu_speed.py` on the rented GPU server. Time per sample for big batches (16,384–320,000 samples,
the time per sample stops improving above about 16,384). fp16 = 16-bit math (`torch.autocast`), which uses the GPU's
tensor cores. PyMatching on the same server's CPU, 1 core, all 80,000 test samples.

| Decoder | Test error | Gap | fp32 | fp16 | Samples per second (fp16) | vs PyMatching |
|---|---|---|---|---|---|---|
| CNN 128 x 7 (run 22) | 5.78 % | −4.1 % | 2.72 us | **1.27 us** | 0.79 M | 2.9x faster |
| CNN 128 x 5 (run 21) | 5.90 % | −2.0 % | 1.91 us | **0.90 us** | 1.1 M | 4.1x faster |
| CNN 64 x 5 (run 23) | 5.92 % | −1.8 % | 0.69 us | **0.32 us** | 3.2 M | 11.6x faster |
| CNN 32 x 3 (run 19) | 6.43 % | +6.7 % | 0.18 us | **0.08 us** | 12.6 M | 46x faster |
| **PyMatching** (1 CPU core) | 6.02 % | 0 | 3.69 us | — | 0.27 M | reference |

- **fp16 does not change accuracy:** only 3–12 of 80,000 answers differ from fp32 (run 22: 5.775 % vs 5.774 %).
- Batch size matters a lot (run 23, fp16, per sample): batch 1 = 509 us, 64 = 7.7 us, 1,024 = 0.48 us,
  16,384+ = 0.32 us. One sample on the 3090 takes 250–650 us: the GPU does not help real-time (latency) decoding.
- With big batches on the GPU, **every CNN is faster per sample than PyMatching, including the most accurate one**.
  Run 23 (64 x 5) is a good middle choice for offline decoding: more accurate than PyMatching and about 12x faster.
- Fairness: PyMatching used 1 of 6 CPU cores. Spread over all 6 it could reach about 0.6 us per sample, still slower
  than 64 x 5 on the GPU. A batch is answered all at once: 16,384 samples take 5 ms (64 x 5) to 21 ms (128 x 7),
  so this is throughput, not latency.
- Compared with the Mac GPU (mps, fp32): the 3090 is 1.6x (32 x 3) to 7.6x (128 x 7) faster in fp32, more with fp16.
- From 2026-12-07, runs on the GPU server use `KEEP_BEST`, `LR`, `SCHEDULE` and record `best_epoch`, `val_acc`
  and `train_seconds` in the result CSV. Logs of server runs are in `results/logs/`.

