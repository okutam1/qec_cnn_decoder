"""
Step 9 of the project: simple classical baselines, so the CNN is compared with more than PyMatching.

Same data and the SAME 80,000-sample test set as every CNN run:
  1. most frequent class   always answers "not flipped" (the most common label)
  2. logistic regression   a linear model on the flattened alarm image (course week 3)
  3. random forest         100 decision trees, two tree depths (course week 4)
Each is compared with PyMatching and with our best CNN of that distance (read from its results file).
For every model we measure: error rate per noise level, training time, and time to decode ONE sample.

Run:  python 09_baselines.py 3        (distance 3, data_d3_v2.npz, 1M training samples)
      python 09_baselines.py 5        (distance 5, data_d5_v3.npz, 1M of the 5M training samples)
Writes results/baselines_d{D}.csv (one row per model and noise level).
"""

import csv
import os
import sys
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

DISTANCE = int(sys.argv[1]) if len(sys.argv) > 1 else 3
ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET = {3: "data_d3_v2.npz", 5: "data_d5_v3.npz"}[DISTANCE]
MAX_TRAIN = 1_000_000                   # random forests get slow and memory-hungry on more
BEST_CNN = {3: ("CNN run 10 (32x3)", "results_d3_L3_F32_B32_E10_v2.csv"),
            5: ("CNN run 22 (128x7)", "results_d5_L7_F128_B1024_E20_v3_LR0.003_cosine_best.csv")}[DISTANCE]
NOISE_LEVELS = [0.001, 0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.015]

data = np.load(os.path.join(ROOT, "data", DATASET))
rng = np.random.default_rng(0)
idx = rng.permutation(len(data["y_train"]))[:MAX_TRAIN]
X_train = data["X_train"][idx].reshape(len(idx), -1)          # flatten the frames x side x side image
y_train = data["y_train"][idx]
X_test = data["X_test"].reshape(len(data["X_test"]), -1)
y_test, p_test = data["y_test"], data["p_test"]
print(f"distance {DISTANCE}: {len(X_train):,} training samples ({DATASET}), {len(X_test):,} test samples, "
      f"{X_train.shape[1]} input bits", flush=True)


class MostFrequent:
    def fit(self, X, y):
        self.label = int(np.bincount(y).argmax())
        return self

    def predict(self, X):
        return np.full(len(X), self.label, dtype=np.uint8)


models = [
    ("Most frequent class", MostFrequent()),
    ("Logistic regression", LogisticRegression(max_iter=2000)),
    ("Random forest (100 trees, depth 12)", RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=0)),
    ("Random forest (100 trees, full depth)", RandomForestClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=0)),
]

rows = []
for name, model in models:
    t0 = time.time()
    model.fit(X_train, y_train)
    train_s = time.time() - t0
    pred = model.predict(X_test)
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1                # one sample at a time, like a real-time decoder
    one = X_test[3:4]
    for _ in range(20):
        model.predict(one)
    t0 = time.perf_counter()
    for _ in range(200):
        model.predict(one)
    one_us = (time.perf_counter() - t0) / 200 * 1e6
    for p in NOISE_LEVELS:
        m = p_test == np.float32(p)
        rows.append(dict(distance=DISTANCE, model=name, p=p, error=float(np.mean(pred[m] != y_test[m])),
                         train_seconds=round(train_s, 1), one_sample_us=round(one_us, 1), train_samples=len(X_train)))
    print(f"{name:<40} mean error {np.mean(pred != y_test) * 100:6.2f} %   train {train_s:7.1f} s   "
          f"one sample {one_us:8.1f} us", flush=True)

# PyMatching and the best CNN on the same test set, from the CNN's results file
cnn_name, cnn_file = BEST_CNN
for r in csv.DictReader(open(os.path.join(ROOT, "results", cnn_file))):
    for name, key in [("PyMatching", "pymatching_error"), (cnn_name, "cnn_error")]:
        rows.append(dict(distance=DISTANCE, model=name, p=float(r["p"]), error=float(r[key]),
                         train_seconds="", one_sample_us="", train_samples=""))

out = os.path.join(ROOT, "results", f"baselines_d{DISTANCE}.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

pm = np.mean([r["error"] for r in rows if r["model"] == "PyMatching"])
print(f"\nDistance {DISTANCE}, same 80,000 test samples (gap = more mistakes than PyMatching):")
print("| Model | Mean error | Accuracy | Gap to PyMatching | " + " | ".join(f"p={p * 100:g}%" for p in NOISE_LEVELS) + " |")
print("|---|---|---|---|" + "---|" * len(NOISE_LEVELS))
for name in dict.fromkeys(r["model"] for r in rows):
    errs = [r["error"] for r in rows if r["model"] == name]
    mean = np.mean(errs)
    print(f"| {name} | {mean * 100:.2f} % | {(1 - mean) * 100:.2f} % | {(mean - pm) / pm * 100:+.1f} % | "
          + " | ".join(f"{e * 100:.2f}" for e in errs) + " |")
print(f"\nSaved {os.path.relpath(out, ROOT)}")
