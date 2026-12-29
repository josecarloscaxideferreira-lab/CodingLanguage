"""Test the planner's rule, time = max(bytes / bandwidth, ops / speed), on a CPU. Needs numpy."""
import time
import numpy as np

def best(f, n=5):
    def once():
        t = time.perf_counter(); f(); return time.perf_counter() - t
    return min(once() for _ in range(n))

big = np.ones(50_000_000, np.float32)                  # 200 MB
bandwidth = big.nbytes / best(big.sum)                 # read speed, bytes/s
a = np.ones((1500, 1500), np.float32)
speed = 2 * 1500**3 / best(lambda: a @ a)              # arithmetic, FLOP/s
W = np.ones((8000, 8000), np.float32)                  # "model weights", 256 MB
print(f"bandwidth {bandwidth/1e9:.1f} GB/s, speed {speed/1e9:.0f} GFLOPS")
for batch in (1, 8, 32, 128):
    X = np.ones((8000, batch), np.float32)
    predicted = max(W.nbytes / bandwidth, 2 * W.size * batch / speed)
    measured = best(lambda: W @ X)
    print(f"batch {batch:3}: predicted {predicted*1e3:7.1f} ms, measured {measured*1e3:7.1f} ms")
