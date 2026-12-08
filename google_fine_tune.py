"""
Step 8 of the project: train a CNN for ONE patch of Google's chip and test it on REAL data.

Step 7 showed that our CNNs, trained on our own circuit, lose clearly to PyMatching on Google's data.
Here every CNN is trained for exactly the circuit it is tested on (like PyMatching, which gets the noise
model of each patch):
  1. simulate training data from Google's own noisy circuit file of this patch (SI1000 noise model),
     with the noise turned up to several strengths around the real chip's level (the real chip is about
     3-3.5x noisier than Google's file)
  2. train the CNN on it (same CNNDecoder as before; input = rounds + 1 time frames x 4 x 4 for distance 3)
  3. split the 50,000 REAL shots in half (fixed seed): fine-tune the CNN on the first half (optional),
     and test every decoder on the second half, which the CNN never sees
  4. compare on that same real test half: CNN (simulation only), CNN (fine-tuned on real data),
     PyMatching (SI1000 noise model), Google's own decoders, and for 1 round also a lookup table built
     from the real training half (with only 8 alarm bits there are just 256 possible patterns)

Run:  PATCH=d3_at_q6_7 ROUNDS=13 python 08_google_train.py
Settings (environment variables):
      PATCH        patch folder name, e.g. d3_at_q6_7           (required)
      BASIS        Z or X                                       (default Z)
      ROUNDS       1, 10 or 13 (experiments must be in data/google)   (default 13)
      FILTERS, CONV_LAYERS, BATCH_SIZE, LR, EPOCHS              (defaults 64, 5, 1024, 0.003, 20)
      SIM_SHOTS    simulated training samples per noise strength     (default 625000)
      SCALES       noise strengths, times Google's SI1000 file       (default 2,2.5,3,3.5,4,4.5)
      FT_EPOCHS    fine-tuning epochs on the real training half      (default 30; 0 = no fine-tuning)
      FT_LR        fine-tuning learning rate                          (default 1e-4)
      SEED         random seed                                        (default 0)
      AMP          1 = 16-bit (bfloat16) math on the GPU: about 2x faster, same accuracy  (default 0)
Output: results/google/<tag>.csv, weights/google/<tag>.pt (+ _ft.pt), log on stdout
"""

import csv
import json
import os
import re
import time

import numpy as np
import pymatching
import stim
import torch
import torch.nn as nn

from model import CNNDecoder

ROOT = os.path.dirname(os.path.abspath(__file__))
PATCH = os.environ["PATCH"]
BASIS = os.environ.get("BASIS", "Z")
ROUNDS = int(os.environ.get("ROUNDS", 13))
FILTERS = int(os.environ.get("FILTERS", 64))
CONV_LAYERS = int(os.environ.get("CONV_LAYERS", 5))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 1024))
LR = float(os.environ.get("LR", 3e-3))
EPOCHS = int(os.environ.get("EPOCHS", 20))
SIM_SHOTS = int(os.environ.get("SIM_SHOTS", 625_000))
SCALES = [float(s) for s in os.environ.get("SCALES", "2,2.5,3,3.5,4,4.5").split(",")]
FT_EPOCHS = int(os.environ.get("FT_EPOCHS", 30))
FT_LR = float(os.environ.get("FT_LR", 1e-4))
SEED = int(os.environ.get("SEED", 0))
AMP = os.environ.get("AMP", "0") == "1"
EXP = os.path.join(ROOT, "data", "google", "google_105Q_surface_code_d3_d5_d7", PATCH, BASIS, f"r{ROUNDS:02d}")
TAG = f"{PATCH}_{BASIS}_r{ROUNDS:02d}_L{CONV_LAYERS}_F{FILTERS}_B{BATCH_SIZE}_E{EPOCHS}_LR{LR:g}_N{SIM_SHOTS * len(SCALES)}"
if SEED != 0:
    TAG += f"_S{SEED}"
if AMP:
    TAG += "_bf16"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
AMP = AMP and DEVICE.type == "cuda"


def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP)
torch.manual_seed(SEED)


def read_b8(path, **kw):
    return stim.read_shot_data_file(path=path, format="b8", **kw)


def scaled_circuit(text, s):
    """Google's noisy circuit with every error probability multiplied by s."""
    return stim.Circuit(re.sub(r"(DEPOLARIZE[12]|X_ERROR|Z_ERROR)\(([0-9.e-]+)\)",
                               lambda m: f"{m.group(1)}({float(m.group(2)) * s:.6g})", text))


# ---------- detector -> (frame, row, col) on a grid like ours ----------
meta = json.load(open(os.path.join(EXP, "metadata.json")))
ideal = stim.Circuit.from_file(os.path.join(EXP, "circuit_ideal.stim"))
noisy_text = open(os.path.join(EXP, "circuit_noisy_si1000.stim")).read()
d = meta["distance"]
meas = {tuple(q) for q in meta["meas_qubit_coords"]}
umin = min(x + y for x, y in meta["data_qubit_coords"])     # grid turned by 45 degrees: u = x + y, v = x - y
vmin = min(x - y for x, y in meta["data_qubit_coords"])
cells = []
for k, c in sorted(ideal.get_detector_coordinates().items()):
    triples = [c[i:i + 3] for i in range(0, len(c), 3)]
    x, y = next((t[0], t[1]) for t in triples if (t[0], t[1]) in meas)   # the check qubit of this detector
    frame = int(max(t[2] for t in triples))                               # final detectors -> last frame
    cells.append((frame, int(x - y - vmin + 1) // 2, int(x + y - umin + 1) // 2))
assert len(set(cells)) == len(cells), "two detectors on the same spot"
FRAMES, SIDE = ROUNDS + 1, d + 1
idx_t, idx_r, idx_c = (np.array(v) for v in zip(*cells))


def to_images(alarms):
    images = np.zeros((len(alarms), FRAMES, SIDE, SIDE), dtype=np.uint8)
    images[:, idx_t, idx_r, idx_c] = alarms
    return images


# ---------- 1. simulated training data from Google's circuit ----------
t0 = time.time()
X_sim, y_sim = [], []
for i, s in enumerate(SCALES):
    a, l = scaled_circuit(noisy_text, s).compile_detector_sampler(seed=1000 * (SEED + 1) + i).sample(
        SIM_SHOTS, separate_observables=True)
    X_sim.append(to_images(a))
    y_sim.append(l[:, 0].astype(np.uint8))
X_sim, y_sim = torch.from_numpy(np.concatenate(X_sim)), torch.from_numpy(np.concatenate(y_sim)).float()
print(f"{TAG}\nsimulated {len(X_sim):,} samples at noise x{SCALES} in {time.time() - t0:.0f}s, "
      f"input {FRAMES} frames x {SIDE}x{SIDE}, flipped {y_sim.mean():.3f}, device {DEVICE}", flush=True)

# ---------- real data, split in half ----------
real_alarms = read_b8(os.path.join(EXP, "detection_events.b8"), num_detectors=ideal.num_detectors)
real_y = read_b8(os.path.join(EXP, "obs_flips_actual.b8"), num_observables=1)[:, 0].astype(np.uint8)
order = np.random.default_rng(12345).permutation(len(real_y))      # same split for every run of this experiment
tr, te = order[:len(order) // 2], order[len(order) // 2:]
X_real = torch.from_numpy(to_images(real_alarms))


def predict(model, X, chunk=16384):
    model.eval()
    with torch.no_grad(), autocast():
        out = [(model(X[i:i + chunk].to(DEVICE).float()) > 0).cpu() for i in range(0, len(X), chunk)]
    model.train()
    return torch.cat(out).numpy().astype(np.uint8)


def train(model, X, y, epochs, lr, batch, X_val, y_val, schedule=True):
    """Adam + warm-up/cosine learning rate, keeps the weights of the best validation epoch."""
    X, y = X.to(DEVICE), y.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = epochs * ((len(X) + batch - 1) // batch)
    warm = max(1, steps // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 if not schedule else
                                              (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, steps - warm))))
    loss_fn = nn.BCEWithLogitsLoss()
    best = (-1.0, 0, None)
    for ep in range(1, epochs + 1):
        t = time.time()
        perm = torch.randperm(len(X), device=DEVICE)
        for i in range(0, len(X), batch):
            j = perm[i:i + batch]
            with autocast():
                loss = loss_fn(model(X[j].float()).float(), y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        acc = float((predict(model, X_val) == y_val.numpy().astype(np.uint8)).mean())
        print(f"  epoch {ep:>2}  loss {loss.item():.4f}  validation accuracy {acc:.4f}  ({time.time() - t:.1f}s)", flush=True)
        if acc > best[0]:
            best = (acc, ep, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    return best[0], best[1]


# ---------- 2. train on simulation ----------
perm = torch.randperm(len(X_sim))
n_val = len(X_sim) // 10
model = CNNDecoder(FRAMES, SIDE, filters=FILTERS, conv_layers=CONV_LAYERS).to(DEVICE)
print(f"training on simulation: {CONV_LAYERS} conv layers x {FILTERS} filters, "
      f"{sum(p.numel() for p in model.parameters()):,} weights", flush=True)
t0 = time.time()
sim_val_acc, sim_best_epoch = train(model, X_sim[perm[n_val:]], y_sim[perm[n_val:]], EPOCHS, LR, BATCH_SIZE,
                                    X_sim[perm[:n_val]], y_sim[perm[:n_val]])
train_minutes = (time.time() - t0) / 60
os.makedirs(os.path.join(ROOT, "weights", "google"), exist_ok=True)
torch.save(model.state_dict(), os.path.join(ROOT, "weights", "google", f"{TAG}.pt"))
cnn_sim = predict(model, X_real[te])

# ---------- 3. fine-tune on the real training half (90 % train / 10 % validation) ----------
cnn_ft, ft_best_epoch = None, 0
if FT_EPOCHS > 0:
    n_ft_val = len(tr) // 10
    ft_tr, ft_val = tr[n_ft_val:], tr[:n_ft_val]
    y_real = torch.from_numpy(real_y).float()
    print("fine-tuning on real data:", flush=True)
    _, ft_best_epoch = train(model, X_real[ft_tr], y_real[ft_tr], FT_EPOCHS, FT_LR, 256,
                             X_real[ft_val], y_real[ft_val], schedule=False)
    torch.save(model.state_dict(), os.path.join(ROOT, "weights", "google", f"{TAG}_ft.pt"))
    cnn_ft = predict(model, X_real[te])

# ---------- 4. all decoders on the same real test half ----------
y_te = real_y[te]
res = {"CNN (simulation only)": float(np.mean(cnn_sim != y_te))}
if cnn_ft is not None:
    res["CNN (fine-tuned on real)"] = float(np.mean(cnn_ft != y_te))
matcher = pymatching.Matching.from_detector_error_model(stim.Circuit(noisy_text).detector_error_model(decompose_errors=True))
res["PyMatching (SI1000)"] = float(np.mean(matcher.decode_batch(real_alarms[te])[:, 0] != y_te))
for pw in sorted(os.listdir(os.path.join(EXP, "decoding_results"))):
    pred = read_b8(os.path.join(EXP, "decoding_results", pw, "obs_flips_predicted.b8"), num_observables=1)[:, 0]
    res["Google " + pw] = float(np.mean(pred[te] != y_te))
if ideal.num_detectors <= 20:
    # lookup table from the real training half: most common label per alarm pattern (PyMatching if unseen)
    keys_tr = np.packbits(real_alarms[tr], axis=1, bitorder="little")
    keys_te = np.packbits(real_alarms[te], axis=1, bitorder="little")
    keys_tr = [k.tobytes() for k in keys_tr]
    counts = {}
    for k, lab in zip(keys_tr, real_y[tr]):
        c = counts.setdefault(k, [0, 0])
        c[lab] += 1
    pm_te = matcher.decode_batch(real_alarms[te])[:, 0]
    lut = np.array([(int(counts[k.tobytes()][1] > counts[k.tobytes()][0]) if k.tobytes() in counts else pm_te[i])
                    for i, k in enumerate(keys_te)])
    res["Lookup table (real training half)"] = float(np.mean(lut != y_te))

print(f"\nREAL test half: {len(te):,} shots of {PATCH} {BASIS} r{ROUNDS:02d}")
for k, v in res.items():
    print(f"  {k:<55} {v * 100:6.3f} %  ({int(round(v * len(te)))} mistakes)")

os.makedirs(os.path.join(ROOT, "results", "google"), exist_ok=True)
with open(os.path.join(ROOT, "results", "google", f"{TAG}.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["patch", "basis", "rounds", "filters", "conv_layers", "batch_size", "lr", "epochs", "sim_samples",
                "scales", "seed", "sim_val_acc", "sim_best_epoch", "ft_epochs", "ft_lr", "ft_best_epoch",
                "train_minutes", "test_shots", "decoder", "error"])
    for k, v in res.items():
        w.writerow([PATCH, BASIS, ROUNDS, FILTERS, CONV_LAYERS, BATCH_SIZE, LR, EPOCHS, len(X_sim),
                    "/".join(map(str, SCALES)), SEED, round(sim_val_acc, 5), sim_best_epoch, FT_EPOCHS, FT_LR,
                    ft_best_epoch, round(train_minutes, 1), len(te), k, v])
print(f"Saved results/google/{TAG}.csv")
