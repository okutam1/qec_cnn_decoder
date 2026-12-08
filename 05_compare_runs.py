"""
Step 5 of the project: one table that compares all trained CNNs of one distance with PyMatching.

For every results/results_<tag>.csv of the chosen distance it shows the settings, the error
compared with PyMatching, the training time, and the decoding speed of weights/cnn_<tag>.pt.
Speeds are measured again here, on this machine, so all rows are comparable:
  - one sample:  the CNN decodes a single sample on the CPU (1 thread), as a real-time decoder would
  - batched:     time per sample when 16,384 samples are decoded at once (GPU if available)
PyMatching is timed the same two ways on the same test samples.

Run:  python 05_compare_runs.py 5          (distance 5)
Writes results/compare_d{D}.csv
"""

import csv
import glob
import os
import sys
import time

import numpy as np
import pymatching
import stim
import torch

from model import CNNDecoder

DISTANCE = int(sys.argv[1]) if len(sys.argv) > 1 else 5
ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")
WEIGHTS_DIR = os.path.join(ROOT, "weights")
DATA_FILE = os.path.join(ROOT, "data", f"data_d{DISTANCE}.npz")   # every version has the same test set
torch.set_num_threads(1)


def per_call_us(fn, repeats):
    for _ in range(min(50, repeats)):          # warm-up
        fn()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - t0) / repeats * 1e6


if torch.cuda.is_available():
    GPU = torch.device("cuda")
elif torch.backends.mps.is_available():
    GPU = torch.device("mps")
else:
    GPU = torch.device("cpu")


def sync():
    if GPU.type == "cuda":
        torch.cuda.synchronize()
    elif GPU.type == "mps":
        torch.mps.synchronize()


data = np.load(DATA_FILE)
X = torch.tensor(data["X_test"][:16384], dtype=torch.float32)
frames, side = X.shape[1], X.shape[2]

# PyMatching speed, on raw alarms read back from the test images (p = 1 %)
p = 0.010
circuit = stim.Circuit.generated(
    "surface_code:rotated_memory_z", distance=DISTANCE, rounds=DISTANCE,
    after_clifford_depolarization=p, before_round_data_depolarization=p,
    before_measure_flip_probability=p, after_reset_flip_probability=p)
images = data["X_test"][data["p_test"] == np.float32(p)]
alarms = np.stack([images[:, int(t), int(y) // 2, int(x) // 2]
                   for _, (x, y, t) in sorted(circuit.get_detector_coordinates().items())], axis=1).astype(bool)
matcher = pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True))
pm_one = per_call_us(lambda: matcher.decode(alarms[3]), 5000)
pm_batch = per_call_us(lambda: matcher.decode_batch(alarms), 3) / len(alarms)

rows = []
for path in sorted(glob.glob(os.path.join(RESULTS_DIR, f"results_d{DISTANCE}*.csv"))):
    tag = os.path.basename(path)[len("results_"):-len(".csv")]
    res = list(csv.DictReader(open(path)))
    cnn_err = np.mean([float(r["cnn_error"]) for r in res])
    pm_err = np.mean([float(r["pymatching_error"]) for r in res])
    r0 = res[0]
    filters, layers = int(r0["filters"]), int(r0["conv_layers"])
    model = CNNDecoder(frames, side, filters=filters, conv_layers=layers)
    model.load_state_dict(torch.load(os.path.join(WEIGHTS_DIR, f"cnn_{tag}.pt"), map_location="cpu"))
    model.eval()
    with torch.inference_mode():
        one = per_call_us(lambda: model(X[:1]), 1000)
        model.to(GPU)
        Xg = X.to(GPU)
        batch = per_call_us(lambda: (model(Xg), sync()), 10) / len(X)
    rows.append(dict(
        tag=tag, dataset=r0["dataset"], filters=filters, conv_layers=layers,
        weights=sum(q.numel() for q in model.parameters()), batch_size=int(r0["batch_size"]),
        epochs=int(r0["epochs"]), lr=r0.get("lr", "0.001"), schedule=r0.get("schedule", "constant"),
        val_acc=r0.get("val_acc", ""), train_minutes=round(float(r0["train_seconds"]) / 60, 1) if r0.get("train_seconds") else "",
        cnn_error_pct=round(cnn_err * 100, 2), pymatching_error_pct=round(pm_err * 100, 2),
        gap_pct=round((cnn_err - pm_err) / pm_err * 100, 1),
        one_sample_us=round(one, 1), batched_us=round(batch, 2)))
    print(f"measured {tag}", flush=True)

# PyMatching as its own row (reference). decode_batch is not parallel: it decodes the samples one after
# another on one CPU core, so its batched time is about the same as its one-sample time.
pm_mean = np.mean([float(r["pymatching_error"]) for r in csv.DictReader(open(path))])
rows.append(dict({k: "" for k in rows[0]}, tag="pymatching", filters="PyMatching", cnn_error_pct=round(pm_mean * 100, 2),
                 pymatching_error_pct=round(pm_mean * 100, 2), gap_pct=0.0,
                 one_sample_us=round(pm_one, 1), batched_us=round(pm_batch, 2)))
rows.sort(key=lambda r: r["gap_pct"])   # PyMatching lands between the CNNs that beat it and those that don't
out = os.path.join(RESULTS_DIR, f"compare_d{DISTANCE}.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

print(f"\nDistance {DISTANCE}: CNN runs vs PyMatching (gap < 0 = CNN makes fewer mistakes). Speeds on this machine, "
      f"one sample on CPU (1 thread), batched on {GPU.type}.")
print(f"PyMatching: one sample {pm_one:.1f} us, batched {pm_batch:.2f} us\n")
print("| Filters | Layers | Weights | Batch | Epochs | LR | Schedule | Dataset | Train min | CNN err % | PM err % | Gap | 1 sample us | Batched us |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    if r["tag"] == "pymatching":
        print(f"| **PyMatching** | | | | | | | | | {r['cnn_error_pct']} | {r['pymatching_error_pct']} | 0 (reference) | "
              f"{r['one_sample_us']} | {r['batched_us']} (1 CPU core) |")
        continue
    print(f"| {r['filters']} | {r['conv_layers']} | {r['weights']:,} | {r['batch_size']} | {r['epochs']} | {float(r['lr']):g} | "
          f"{r['schedule']} | {r['dataset']} | {r['train_minutes']} | {r['cnn_error_pct']} | {r['pymatching_error_pct']} | "
          f"{r['gap_pct']:+.1f} % | {r['one_sample_us']} | {r['batched_us']} |")
print(f"\nSaved {os.path.relpath(out, ROOT)}")
