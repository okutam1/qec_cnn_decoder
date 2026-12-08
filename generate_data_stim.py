"""
Step 2 of the project: generate training/test data for the CNN.

For each noise level p:
  1. build the surface-code circuit (the fake quantum computer)
  2. run it many times -> alarm bits + label (was the stored bit flipped?)
  3. place every alarm bit at its grid position -> small images over time
Everything is saved to one .npz file per grid size.

Run:  python 02_generate_data.py                    distance 3, 25,000 training samples per noise level -> data/data_d3.npz
      python 02_generate_data.py 5                  distance 5 -> data/data_d5.npz
      python 02_generate_data.py 3 125000 v2        distance 3, 125,000 per noise level -> data/data_d3_v2.npz

Arguments: [distance] [training samples per noise level] [dataset version name]
The TEST set is always the same (10,000 per noise level, same seeds), whatever the training size,
so results from different dataset versions can be compared directly.
"""

import os
import sys

import numpy as np
import stim

DISTANCE = int(sys.argv[1]) if len(sys.argv) > 1 else 3
VERSION = sys.argv[3] if len(sys.argv) > 3 else ""      # e.g. "v2" -> data_d3_v2.npz
NOISE_LEVELS = [0.001, 0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.015]
TRAIN_SHOTS = int(sys.argv[2]) if len(sys.argv) > 2 else 25_000   # per noise level
TEST_SHOTS = 10_000    # per noise level, never used for training - keep fixed for fair comparison
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def make_circuit(d: int, p: float) -> stim.Circuit:
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=d,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def to_images(circuit: stim.Circuit, alarms: np.ndarray) -> np.ndarray:
    """Put each alarm bit at its (time, row, column) position on the grid."""
    coords = circuit.get_detector_coordinates()
    side = DISTANCE + 1                  # 4x4 for d=3, 6x6 for d=5, 8x8 for d=7
    frames = DISTANCE + 1                # start + (d-1) rounds + end
    images = np.zeros((len(alarms), frames, side, side), dtype=np.uint8)
    for k, (x, y, t) in coords.items():
        images[:, int(t), int(y) // 2, int(x) // 2] = alarms[:, k]
    return images


def generate(shots: int, seed: int):
    X, y, P = [], [], []
    for i, p in enumerate(NOISE_LEVELS):
        circuit = make_circuit(DISTANCE, p)
        sampler = circuit.compile_detector_sampler(seed=seed + i)
        alarms, labels = sampler.sample(shots=shots, separate_observables=True)
        X.append(to_images(circuit, alarms))
        y.append(labels[:, 0].astype(np.uint8))
        P.append(np.full(shots, p, dtype=np.float32))
    return np.concatenate(X), np.concatenate(y), np.concatenate(P)


if __name__ == "__main__":
    X_train, y_train, p_train = generate(TRAIN_SHOTS, seed=1000)
    X_test, y_test, p_test = generate(TEST_SHOTS, seed=2000)   # different seed = new runs

    name = f"data_d{DISTANCE}_{VERSION}.npz" if VERSION else f"data_d{DISTANCE}.npz"
    os.makedirs(DATA_DIR, exist_ok=True)
    out = os.path.join(DATA_DIR, name)
    np.savez_compressed(out, X_train=X_train, y_train=y_train, p_train=p_train,
                        X_test=X_test, y_test=y_test, p_test=p_test)

    print(f"Saved {out}")
    print(f"Train: {X_train.shape}  (samples, time frames, rows, columns)")
    print(f"Test:  {X_test.shape}")
    print(f"Share of flipped labels: train {y_train.mean():.1%}, test {y_test.mean():.1%}")
    print("\nOne training image (label = %d, p = %.3f):" % (y_train[5], p_train[5]))
    for t in range(X_train.shape[1]):
        print(f" frame {t}:", X_train[5, t].tolist())
