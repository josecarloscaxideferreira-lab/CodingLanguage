import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import time
import numpy as np

def median(f, n=7):
    f()
    times = []
    for _ in range(n):
        t = time.perf_counter(); f(); times.append(time.perf_counter() - t)
    return sorted(times)[n // 2]

big = np.ones(50_000_000, np.float32)
bandwidth = big.nbytes / median(big.sum)
a = np.ones((1500, 1500), np.float32)
peak = 2 * 1500**3 / median(lambda: a @ a)
W = np.ones((8192, 8192), np.float32)
table = []
for batch in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
    X = np.ones((8192, batch), np.float32)
    table.append(f"{batch}:{2 * W.size * batch / median(lambda: W @ X) / peak:.3f}")
memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
print(f"chip cpu memory={memory:.1f} bandwidth={bandwidth/1e12:.5f} "
      f"fp32={peak/1e15:.7f} eff_compute={','.join(table)}")
