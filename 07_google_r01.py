"""
Step 7 of the project: apply our trained CNNs (trained only on our own stim simulations) to REAL data
from Google's quantum chip (Willow, 105 qubits; Zenodo record 13273331, "Quantum error correction below
the surface code threshold").

Our CNNs expect d rounds of checks (distance 3 -> 4 time frames, distance 5 -> 6). Google's experiments
have 1, 10, 13, ... rounds, so only the 1-round experiments (r01) fit: a 1-round experiment looks like one
of our experiments in which nothing happened in the middle rounds. Its alarms go into the first and the
last time frame; the middle frames stay 0.

Google's grid is turned 45 degrees and can be mirrored compared with ours. We try all 8 rotations/mirrors,
keep those that put Google's first-round checks exactly on our first-round check positions, and pick the
final one with SIMULATED data from Google's own noisy circuit file (never with the real data).

Compared on the same real shots: our CNN, PyMatching (open source, with Google's SI1000 noise model),
and Google's own decoders (predictions stored in the dataset).

Needs data/google/google_105Q_surface_code_d3_d5_d7/<patch>/<basis>/r01/ (see EXPERIMENTS.md).
Run:  python 07_google_r01.py          -> results/google_r01.csv
"""

import csv
import glob
import json
import os
import re

import numpy as np
import pymatching
import stim
import torch

from model import CNNDecoder

ROOT = os.path.dirname(os.path.abspath(__file__))
GOOGLE_DIR = os.path.join(ROOT, "data", "google", "google_105Q_surface_code_d3_d5_d7")
MODELS = {   # distance -> list of (name, filters, conv_layers, weight file)
    3: [("CNN d3 run 10 (32x3)", 32, 3, "cnn_d3_L3_F32_B32_E10_v2.pt")],
    5: [("CNN d5 run 22 (128x7)", 128, 7, "cnn_d5_L7_F128_B1024_E20_v3_LR0.003_cosine_best.pt"),
        ("CNN d5 run 23 (64x5)", 64, 5, "cnn_d5_L5_F64_B64_E20_v3_cosine_best.pt")],
}
SIM_SCALE = 3.0      # Google's SI1000 noise turned up to roughly the real chip's alarm rate
SIM_SHOTS = 50_000


def read_b8(path, **kw):
    return stim.read_shot_data_file(path=path, format="b8", **kw)


def our_check_cells(d):
    """Grid cells (row, col) of the checks that have alarms in the first and in the last frame of our circuit."""
    c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d)
    first = {(int(y) // 2, int(x) // 2) for x, y, t in c.get_detector_coordinates().values() if t == 0}
    last = {(int(y) // 2, int(x) // 2) for x, y, t in c.get_detector_coordinates().values() if t == d}
    return first, last


def google_cells(circuit, meta):
    """For every Google detector: (time layer 0/1, row, col) on a grid like ours (before rotation/mirroring)."""
    meas = {tuple(q) for q in meta["meas_qubit_coords"]}
    data = meta["data_qubit_coords"]
    umin = min(x + y for x, y in data)       # turn the grid by 45 degrees: u = x + y, v = x - y
    vmin = min(x - y for x, y in data)
    out = []
    for k, c in sorted(circuit.get_detector_coordinates().items()):
        triples = [c[i:i + 3] for i in range(0, len(c), 3)]
        x, y = next((t[0], t[1]) for t in triples if (t[0], t[1]) in meas)   # the check qubit of this detector
        layer = int(max(t[2] for t in triples))
        col = int(x + y - umin + 1) // 2      # data qubits land on odd coordinates 1..2d-1, checks on even ones
        row = int(x - y - vmin + 1) // 2
        out.append((layer, row, col))
    return out


def symmetries(d):
    n = d   # cells go from 0 to d
    return [lambda r, c: (r, c), lambda r, c: (c, r), lambda r, c: (n - r, c), lambda r, c: (r, n - c),
            lambda r, c: (n - r, n - c), lambda r, c: (n - c, r), lambda r, c: (c, n - r), lambda r, c: (n - c, n - r)]


def to_images(alarms, cells, sym, d):
    images = np.zeros((len(alarms), d + 1, d + 1, d + 1), dtype=np.float32)
    for k, (layer, r, c) in enumerate(cells):
        rr, cc = sym(r, c)
        images[:, 0 if layer == 0 else d, rr, cc] = alarms[:, k]
    return torch.from_numpy(images)


def cnn_predict(model, images):
    with torch.inference_mode():
        return np.concatenate([(model(images[i:i + 16384]) > 0).numpy() for i in range(0, len(images), 16384)])


def scaled_circuit(text, s):
    return stim.Circuit(re.sub(r"(DEPOLARIZE[12]|X_ERROR|Z_ERROR)\(([0-9.e-]+)\)",
                               lambda m: f"{m.group(1)}({float(m.group(2)) * s:.6g})", text))


models = {}
for d, entries in MODELS.items():
    for name, f, layers, w in entries:
        m = CNNDecoder(d + 1, d + 1, filters=f, conv_layers=layers)
        m.load_state_dict(torch.load(os.path.join(ROOT, "weights", w), map_location="cpu"))
        models[name] = m.eval()

rows = []
for exp in sorted(glob.glob(os.path.join(GOOGLE_DIR, "d*_at_*", "[XZ]", "r01"))):
    patch, basis = exp.split(os.sep)[-3], exp.split(os.sep)[-2]
    d = int(patch[1])
    meta = json.load(open(os.path.join(exp, "metadata.json")))
    ideal = stim.Circuit.from_file(os.path.join(exp, "circuit_ideal.stim"))
    noisy_text = open(os.path.join(exp, "circuit_noisy_si1000.stim")).read()
    det = read_b8(os.path.join(exp, "detection_events.b8"), num_detectors=ideal.num_detectors)
    obs = read_b8(os.path.join(exp, "obs_flips_actual.b8"), num_observables=1)[:, 0]

    # 1. orientation: keep the rotations/mirrors that put Google's checks exactly on ours
    cells = google_cells(ideal, meta)
    first, last = our_check_cells(d)
    candidates = [s for s in symmetries(d)
                  if {s(r, c) for t, r, c in cells if t == 0} == first and {s(r, c) for t, r, c in cells if t == 1} == last]
    assert candidates, f"no orientation fits {exp}"

    # 2. pick among them with SIMULATED shots of Google's circuit (not the real data)
    sim = scaled_circuit(noisy_text, SIM_SCALE)
    sim_det, sim_obs = sim.compile_detector_sampler(seed=1).sample(SIM_SHOTS, separate_observables=True)
    row = dict(patch=patch, basis=basis, distance=d, shots=len(obs), raw_flip_rate=round(float(obs.mean()), 4))
    for name, model in models.items():
        if not name.startswith(f"CNN d{d}"):
            continue
        sim_err = [np.mean(cnn_predict(model, to_images(sim_det, cells, s, d)) != sim_obs[:, 0]) for s in candidates]
        best = candidates[int(np.argmin(sim_err))]
        # 3. the real test
        row[name] = float(np.mean(cnn_predict(model, to_images(det, cells, best, d)) != obs))
        row[name + " (on simulation)"] = float(min(sim_err))
    matcher = pymatching.Matching.from_detector_error_model(
        stim.Circuit(noisy_text).detector_error_model(decompose_errors=True))
    row["PyMatching (SI1000)"] = float(np.mean(matcher.decode_batch(det)[:, 0] != obs))
    for pw in sorted(os.listdir(os.path.join(exp, "decoding_results"))):
        pred = read_b8(os.path.join(exp, "decoding_results", pw, "obs_flips_predicted.b8"), num_observables=1)[:, 0]
        row["Google " + pw] = float(np.mean(pred != obs))
    rows.append(row)
    print(f"{patch} {basis}: candidates {len(candidates)} | " +
          " | ".join(f"{k} {v:.4f}" for k, v in row.items() if isinstance(v, float) and k != "raw_flip_rate"), flush=True)

out = os.path.join(ROOT, "results", "google_r01.csv")
keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k) if k in rows[-1] else 99)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)

# pooled over all patches and both bases (equal shots per experiment -> plain mean)
print("\nPooled logical error rate on REAL data (1 round, all patches, X and Z basis):")
for d in (3, 5):
    sel = [r for r in rows if r["distance"] == d]
    print(f"  distance {d}: {len(sel)} experiments, {sum(r['shots'] for r in sel):,} real shots")
    for k in keys:
        vals = [r.get(k) for r in sel]
        if all(isinstance(v, float) for v in vals) and k != "raw_flip_rate" and vals:
            print(f"    {k:<60} {np.mean(vals) * 100:6.3f} %")
print(f"\nSaved {os.path.relpath(out, ROOT)}")
