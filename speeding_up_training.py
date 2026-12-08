"""
Step 6 of the project: how fast do the distance-5 CNNs decode in big batches on an NVIDIA GPU?

For each model: test error in 32-bit (fp32) and 16-bit (fp16) math, and the time per sample for batch sizes
1 ... 320,000 in both precisions. At the end, PyMatching on this machine's CPU (1 core) for comparison.
Needs a CUDA GPU (results in EXPERIMENTS.md were measured on an RTX 3090).

Run:  python 06_gpu_speed.py
"""
import os, time, numpy as np, torch, stim, pymatching
from model import CNNDecoder

R = os.path.dirname(os.path.abspath(__file__)) + "/"
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
d = np.load(R + "data/data_d5_v2.npz")
X_all = torch.tensor(d["X_test"], dtype=torch.float32)          # 80,000 samples
X_big = X_all.repeat(4, 1, 1, 1).to(dev)                      # 320,000 for the largest batches
y_test = d["y_test"]

MODELS = [
    ("128x7", 128, 7, "cnn_d5_L7_F128_B1024_E20_v3_LR0.003_cosine_best.pt"),
    ("128x5", 128, 5, "cnn_d5_L5_F128_B1024_E20_v3_LR0.003_cosine_best.pt"),
    ("64x5 B64", 64, 5, "cnn_d5_L5_F64_B64_E20_v3_cosine_best.pt"),
    ("32x3", 32, 3, "cnn_d5_L3_F32_B1024_E20_v3_LR0.003_cosine_best.pt"),
]


def timed(fn, reps):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


for name, F, L, w in MODELS:
    m = CNNDecoder(6, 6, filters=F, conv_layers=L)
    m.load_state_dict(torch.load(R + "weights/" + w, map_location="cpu"))
    m = m.to(dev).eval()
    with torch.inference_mode():
        # accuracy check: fp16 must give the same answers as fp32
        p32 = torch.cat([m(X_all[i:i + 16384].to(dev)) > 0 for i in range(0, len(X_all), 16384)]).cpu().numpy()
        with torch.autocast("cuda", dtype=torch.float16):
            p16 = torch.cat([m(X_all[i:i + 16384].to(dev)) > 0 for i in range(0, len(X_all), 16384)]).cpu().numpy()
        print(f"\n{name}: test error fp32 {np.mean(p32 != y_test):.4%}, fp16 {np.mean(p16 != y_test):.4%}, "
              f"answers differ on {int((p32 != p16).sum())} of {len(y_test)} samples")
        for prec in ["fp32", "fp16"]:
            mm = m.to(memory_format=torch.channels_last) if prec == "fp16" else m
            for b in [1, 64, 1024, 16384, 65536, 320000]:
                xb = X_big[:b].contiguous(memory_format=torch.channels_last) if prec == "fp16" else X_big[:b]

                def run():
                    with torch.autocast("cuda", dtype=torch.float16, enabled=(prec == "fp16")):
                        mm(xb)
                t = timed(run, 200 if b <= 1024 else 20)
                print(f"  {prec} batch {b:>6}: {t * 1e3:9.3f} ms per batch -> {t / b * 1e6:8.4f} us per sample "
                      f"({b / t / 1e6:6.2f} M samples/s)", flush=True)

# PyMatching on this server's CPU, all 80,000 test samples, 1 core
pm_time, n = 0.0, 0
for p in [0.001, 0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.015]:
    c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=5,
                               after_clifford_depolarization=p, before_round_data_depolarization=p,
                               before_measure_flip_probability=p, after_reset_flip_probability=p)
    im = d["X_test"][d["p_test"] == np.float32(p)]
    a = np.stack([im[:, int(t), int(y) // 2, int(x) // 2]
                  for _, (x, y, t) in sorted(c.get_detector_coordinates().items())], axis=1).astype(bool)
    mt = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
    t0 = time.perf_counter()
    mt.decode_batch(a)
    pm_time += time.perf_counter() - t0
    n += len(a)
print(f"\nPyMatching (server CPU, 1 core), all 80,000 test samples: {pm_time / n * 1e6:.3f} us per sample "
      f"({n / pm_time / 1e6:.2f} M samples/s)")
