"""
Train the CNN decoder and compare it with PyMatching.

What it does:
  1. loads data.npz 
  2. trains the CNN from model.py
  3. tests the CNN
  4. runs PyMatching
  5. prints and saves the comparison per noise level

Run:  python train.py           (distance 3, 10 epochs)
      python train.py 5         (distance 5, 10 epochs)
      python train.py 3 30      (distance 3, 30 epochs)

Settings (environment variables, all optional):
      DATASET      dataset version to train on   
      CONV_LAYERS  number of conv layers         
      FILTERS      filters per conv layer        
      BATCH_SIZE   samples per training step     
      DEVICE       cpu / cuda / mps              
      LR           learning rate                
      SEED         random seed                  
      KEEP_BEST    1 = keep the weights of the epoch with the best validation accuracy 
"""

import csv
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pymatching
import stim
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import CNNDecoder

DISTANCE = int(sys.argv[1]) if len(sys.argv) > 1 else 3
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 10   # how many times the CNN sees the whole training set
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 256))  # samples per training step
LEARNING_RATE = float(os.environ.get("LR", 1e-3))
SCHEDULE = os.environ.get("SCHEDULE", "")             # "" = constant learning rate, "cosine" = warm-up + cosine decay
SEED = int(os.environ.get("SEED", 0))
KEEP_BEST = os.environ.get("KEEP_BEST", "0") == "1"   # keep the best-validation epoch instead of the last one
CONV_LAYERS = int(os.environ.get("CONV_LAYERS", 3))   # number of conv layers in the CNN
FILTERS = int(os.environ.get("FILTERS", 64))           # filters per conv layer
DATASET = os.environ.get("DATASET", "")                # "" = original data_d{D}.npz, "v2" = data_d{D}_v2.npz
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
WEIGHTS_DIR = os.path.join(ROOT, "weights")
RESULTS_DIR = os.path.join(ROOT, "results")
DATA_FILE = os.path.join(DATA_DIR, f"data_d{DISTANCE}_{DATASET}.npz" if DATASET else f"data_d{DISTANCE}.npz")
TAG = f"d{DISTANCE}_L{CONV_LAYERS}_F{FILTERS}_B{BATCH_SIZE}_E{EPOCHS}"   # used in output file names
if DATASET:
    TAG += f"_{DATASET}"
if LEARNING_RATE != 1e-3:                       # extra parts only for non-default settings, so old tags stay the same
    TAG += f"_LR{LEARNING_RATE:g}"
if SCHEDULE:
    TAG += f"_{SCHEDULE}"
if SEED != 0:
    TAG += f"_S{SEED}"
if KEEP_BEST:
    TAG += "_best"
NOISE_LEVELS = [0.001, 0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.015]  # must match too

torch.manual_seed(SEED)


def pick_device():
    wanted = os.environ.get("DEVICE", "auto")
    if wanted != "auto":
        return torch.device(wanted)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = pick_device()


def sync():
    """Wait for the GPU to finish (needed for honest timing)."""
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elif DEVICE.type == "mps":
        torch.mps.synchronize()


# ---------- 1. Load the data ----------
data = np.load(DATA_FILE)
X_train = torch.from_numpy(data["X_train"])     # kept as 0/1 bytes (uint8): 4x less memory than float
y_train = torch.tensor(data["y_train"], dtype=torch.float32)
X_test = torch.tensor(data["X_test"], dtype=torch.float32)
y_test = data["y_test"]
p_test = data["p_test"]

# keep 10% of the training data aside as "validation" to watch for overfitting
n_val = len(X_train) // 10
perm = torch.randperm(len(X_train))
val_idx, tr_idx = perm[:n_val], perm[n_val:]
X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
X_val, y_val = X_train[val_idx].float(), y_train[val_idx]

if DEVICE.type == "cpu":
    # CPU: same DataLoader as in the earlier runs (keeps their results reproducible)
    train_loader = DataLoader(TensorDataset(X_tr.float(), y_tr), batch_size=BATCH_SIZE, shuffle=True)

    def batches():
        yield from train_loader
else:
    # GPU: copy everything to the GPU once (as bytes), then cut shuffled batches there
    X_tr, y_tr = X_tr.to(DEVICE), y_tr.to(DEVICE)

    def batches():
        order = torch.randperm(len(X_tr)).to(DEVICE)
        for start in range(0, len(X_tr), BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            yield X_tr[idx].float(), y_tr[idx]

frames, side = X_train.shape[1], X_train.shape[2]
print(f"Dataset {os.path.relpath(DATA_FILE, ROOT)} | device {DEVICE}")
print(f"Distance {DISTANCE}: input {frames} frames x {side}x{side}, "
      f"{len(tr_idx)} training / {n_val} validation / {len(X_test)} test samples\n")


# ---------- 2. Train ----------
model = CNNDecoder(frames=frames, side=side, filters=FILTERS, conv_layers=CONV_LAYERS).to(DEVICE)
print(f"Model: {CONV_LAYERS} conv layers x {FILTERS} filters, "
      f"{sum(p.numel() for p in model.parameters())} weights | batch size {BATCH_SIZE}, {EPOCHS} epochs\n")
loss_fn = nn.BCEWithLogitsLoss()               # binary cross-entropy (sigmoid included)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
steps_per_epoch = (len(tr_idx) + BATCH_SIZE - 1) // BATCH_SIZE
total_steps = EPOCHS * steps_per_epoch
warmup_steps = max(1, total_steps // 50)       # first 2 % of training: learning rate grows from 0


def lr_factor(step):
    """Multiplier for the learning rate at a given training step."""
    if SCHEDULE != "cosine":
        return 1.0
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + np.cos(np.pi * progress))   # smooth fall from 1 to 0


scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)


def predict(X, chunk=16384):
    """0/1 predictions for a CPU tensor X, computed on DEVICE in chunks; returns a numpy array."""
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(X), chunk):
            logits = model(X[start:start + chunk].to(DEVICE))
            out.append((logits > 0).cpu())      # logit > 0  <=>  probability > 0.5
    model.train()
    return torch.cat(out).numpy().astype(np.uint8)


def accuracy(X, y):
    return float((predict(X) == y.numpy().astype(np.uint8)).mean())


train_start = time.time()
best_acc, best_epoch, best_state = -1.0, EPOCHS, None
for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    total_loss = torch.zeros((), device=DEVICE)
    for images, labels in batches():
        logits = model(images)                  # forward pass: guess
        loss = loss_fn(logits, labels)          # how wrong was the guess?
        optimizer.zero_grad()
        loss.backward()                         # backpropagation
        optimizer.step()                        # adjust the weights a little
        scheduler.step()
        total_loss += loss.detach() * len(labels)   # kept on the device: no slow GPU->CPU copy per step
    val_acc = accuracy(X_val, y_val)
    print(f"epoch {epoch:>2}  loss {total_loss.item() / len(tr_idx):.4f}  "
          f"validation accuracy {val_acc:.4f}  ({time.time() - t0:.1f}s)", flush=True)
    if KEEP_BEST and val_acc > best_acc:
        best_acc, best_epoch = val_acc, epoch
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
train_seconds = time.time() - train_start
if KEEP_BEST:
    model.load_state_dict(best_state)
    val_acc = best_acc
    print(f"Keeping the weights of epoch {best_epoch} (best validation accuracy {best_acc:.4f})")

os.makedirs(WEIGHTS_DIR, exist_ok=True)
torch.save(model.state_dict(), os.path.join(WEIGHTS_DIR, f"cnn_{TAG}.pt"))


# ---------- 3. Test the CNN ----------
predict(X_test[:1024])                          # warm-up (first GPU call is slow)
sync()
t0 = time.perf_counter()
cnn_pred = predict(X_test)
sync()
cnn_us = (time.perf_counter() - t0) / len(X_test) * 1e6


# ---------- 4. PyMatching on the same test samples ----------
# Every alarm bit has its own spot [t, y // 2, x // 2] in the test images, so we read the raw
# alarms back out of X_test. (Re-sampling with seed 2000 + i is not enough: stim gives different
# samples for the same seed on a different machine type, e.g. Mac arm64 vs Linux x86.)
def make_circuit(d, p):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=d, rounds=d,
        after_clifford_depolarization=p, before_round_data_depolarization=p,
        before_measure_flip_probability=p, after_reset_flip_probability=p)


X_test_np = data["X_test"]
pm_pred, pm_time = [], 0.0
for p in NOISE_LEVELS:
    circuit = make_circuit(DISTANCE, p)
    images = X_test_np[p_test == np.float32(p)]
    coords = sorted(circuit.get_detector_coordinates().items())     # detector k -> (x, y, t)
    alarms = np.stack([images[:, int(t), int(y) // 2, int(x) // 2] for _, (x, y, t) in coords],
                      axis=1).astype(bool)
    matcher = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True))
    t0 = time.perf_counter()
    pm_pred.append(matcher.decode_batch(alarms)[:, 0])
    pm_time += time.perf_counter() - t0
pm_pred = np.concatenate(pm_pred).astype(np.uint8)
pm_us = pm_time / len(X_test) * 1e6


# ---------- 5. Compare ----------
rows = []
print(f"\n{'noise p':>8} | {'CNN error rate':>14} | {'PyMatching error rate':>21} | winner")
print("-" * 62)
for p in NOISE_LEVELS:
    mask = p_test == np.float32(p)
    cnn_err = np.mean(cnn_pred[mask] != y_test[mask])
    pm_err = np.mean(pm_pred[mask] != y_test[mask])
    winner = "CNN" if cnn_err < pm_err else ("PyMatching" if pm_err < cnn_err else "tie")
    rows.append(dict(distance=DISTANCE, conv_layers=CONV_LAYERS, filters=FILTERS, batch_size=BATCH_SIZE,
                     epochs=EPOCHS, dataset=DATASET or "v1", device=DEVICE.type, lr=LEARNING_RATE, schedule=SCHEDULE or "constant",
                     seed=SEED, best_epoch=best_epoch, val_acc=round(val_acc, 5), train_seconds=round(train_seconds, 1),
                     p=p, cnn_error=cnn_err, pymatching_error=pm_err))
    print(f"{p:>8.3f} | {cnn_err:>14.5f} | {pm_err:>21.5f} | {winner}")
print(f"\nSpeed per sample: CNN {cnn_us:.2f} us (batched, {DEVICE.type}), PyMatching {pm_us:.2f} us (CPU)")

os.makedirs(RESULTS_DIR, exist_ok=True)
with open(os.path.join(RESULTS_DIR, f"results_{TAG}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot([r["p"] for r in rows], [r["pymatching_error"] for r in rows], "o-", label="PyMatching")
ax.plot([r["p"] for r in rows], [r["cnn_error"] for r in rows], "s-", label="CNN")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Physical noise level p")
ax.set_ylabel("Logical error rate (test set)")
ax.set_title(f"CNN vs PyMatching, distance {DISTANCE} ({CONV_LAYERS} layers, {FILTERS} filters, batch {BATCH_SIZE}, "
             f"{EPOCHS} epochs, lr {LEARNING_RATE:g}{', ' + SCHEDULE if SCHEDULE else ''})", fontsize=9)
ax.grid(True, which="both", alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(RESULTS_DIR, f"results_{TAG}.png"), dpi=150)
print(f"Saved weights/cnn_{TAG}.pt, results/results_{TAG}.csv, results/results_{TAG}.png")
