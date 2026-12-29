"""Measure how arithmetic speed changes with batch size on a CPU. Needs numpy.
usage: python3 calibrate.py [threads]      (default 1)
"""
import os, sys
threads = sys.argv[1] if len(sys.argv) > 1 else "1"
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = threads                  # must be set before importing numpy
import time
import numpy as np

def median(f, n=7):
    f()                                        # warm-up, not timed
    times = []
    for _ in range(n):
        t = time.perf_counter(); f(); times.append(time.perf_counter() - t)
    return sorted(times)[n // 2]

a = np.ones((1500, 1500), np.float32)
peak = 2 * 1500**3 / median(lambda: a @ a)
W = np.ones((8000, 8000), np.float32)
print(f"threads={threads}  square-matrix speed {peak/1e9:.0f} GFLOPS")
print("batch    ms   GFLOPS  share of square")
for batch in (1, 2, 4, 8, 16, 32, 64, 128, 256):
    X = np.ones((8000, batch), np.float32)
    t = median(lambda: W @ X)
    speed = 2 * W.size * batch / t
    print(f"{batch:5} {t*1e3:6.1f} {speed/1e9:7.1f} {speed/peak:9.2f}")
