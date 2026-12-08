"""
Step 1 of the project: run PyMatching (the standard decoder) on simulated
surface-code data and measure how often it fails.

Pipeline for each (grid size, noise level):
  1. stim builds a surface-code circuit with noise of probability p
  2. stim samples many "shots": each shot = alarm pattern (syndrome)
     + the true answer (was the stored bit flipped or not?)
  3. PyMatching looks at each alarm pattern and predicts the answer
  4. We count how often PyMatching's prediction is wrong
     -> this is the LOGICAL ERROR RATE (lower = better decoder)

Run:  python 01_pymatching_baseline.py
Needs: pip install stim pymatching numpy matplotlib
"""

import csv
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pymatching
import stim

DISTANCES = [3, 5, 7]                                  # grid sizes
NOISE_LEVELS = [0.001, 0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.015]
SHOTS = 200_000                                        # samples per setting
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def make_circuit(distance: int, p: float) -> stim.Circuit:
    """Surface code that stores one bit and repeats its checks `distance` times."""
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=distance,
        after_clifford_depolarization=p,     # errors during gate operations
        before_round_data_depolarization=p,  # errors while qubits wait
        before_measure_flip_probability=p,   # alarms that give a wrong answer
        after_reset_flip_probability=p,      # errors when qubits are reset
    )


def show_one_example() -> None:
    """Print one sample so you can see what the data actually looks like."""
    circuit = make_circuit(distance=3, p=0.01)
    sampler = circuit.compile_detector_sampler(seed=7)
    syndromes, answers = sampler.sample(shots=20, separate_observables=True)
    # pick a shot that has some alarms, so it's interesting to look at
    i = int(np.argmax(syndromes.sum(axis=1) > 0))
    s = syndromes[i].astype(int)
    print("=== One example (distance 3, p = 1%) ===")
    print(f"Number of alarm checks in total: {len(s)}  "
          f"(8 checks x 3 rounds + 8 final = {len(s)})")
    print("Alarms (1 = something looks wrong):")
    print("".join(map(str, s)))
    matcher = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True))
    guess = matcher.decode(syndromes[i])
    print(f"True answer (stored bit flipped?): {int(answers[i][0])}")
    print(f"PyMatching's guess:                {int(guess[0])}")
    print()


def run_experiment():
    rows = []
    for d in DISTANCES:
        for p in NOISE_LEVELS:
            circuit = make_circuit(d, p)

            # 1-2. sample alarm patterns + true answers
            sampler = circuit.compile_detector_sampler(seed=42)
            syndromes, answers = sampler.sample(
                shots=SHOTS, separate_observables=True)

            # 3. build PyMatching from the circuit's noise model and decode
            dem = circuit.detector_error_model(decompose_errors=True)
            matcher = pymatching.Matching.from_detector_error_model(dem)
            t0 = time.perf_counter()
            predictions = matcher.decode_batch(syndromes)
            elapsed = time.perf_counter() - t0

            # 4. count mistakes
            mistakes = int(np.sum(np.any(predictions != answers, axis=1)))
            ler = mistakes / SHOTS
            us_per_shot = elapsed / SHOTS * 1e6
            rows.append(dict(distance=d, p=p, shots=SHOTS, mistakes=mistakes,
                             logical_error_rate=ler,
                             decode_us_per_shot=round(us_per_shot, 3),
                             num_detectors=circuit.num_detectors))
            print(f"d={d}  p={p:<6}  alarms/shot={circuit.num_detectors:<4}"
                  f"  mistakes={mistakes:>6}/{SHOTS}"
                  f"  logical error rate={ler:.5f}"
                  f"  speed={us_per_shot:.2f} us/shot")
    return rows


def save(rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "pymatching_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(7, 5))
    for d in DISTANCES:
        pts = [r for r in rows if r["distance"] == d and r["mistakes"] > 0]
        ax.plot([r["p"] for r in pts], [r["logical_error_rate"] for r in pts],
                marker="o", label=f"distance {d}")
    ax.plot(NOISE_LEVELS, NOISE_LEVELS, "k--", alpha=0.4,
            label="no error correction (p)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Physical error rate p (noise level)")
    ax.set_ylabel("Logical error rate (PyMatching mistakes)")
    ax.set_title("PyMatching on the surface code")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "pymatching_results.png"), dpi=150)


if __name__ == "__main__":
    show_one_example()
    results = run_experiment()
    save(results)
    print("\nSaved results/pymatching_results.csv and results/pymatching_results.png")
