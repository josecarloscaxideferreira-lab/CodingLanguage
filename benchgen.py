"""Write a CPU benchmark (bench.py) sized from the models and batches in .plan files.
usage: python3 benchgen.py serve.plan && python3 bench.py > cpu.plan

It is a PROXY: one hidden x hidden float32 matrix multiply (hidden = heads *
head_dim), not the whole model. It calibrates this CPU and no other chip.
"""
import sys
from planner import fields

models, batches, hidden = {}, {1, 256}, 0
for path in sys.argv[1:]:
    for line in open(path):
        words = line.split("#")[0].split()
        if words[:1] == ["model"]:
            models[words[1]] = fields(words[2:])
        elif words[:1] == ["serve"]:
            batches.add(int(fields(words[4:])["batch"]))
            m = models[words[1]]
            hidden = max(hidden, int(m.get("heads", m["kv_heads"])) * int(m["head_dim"]))
if not hidden:
    sys.exit("no serve lines found")
batches = sorted(batches | {2**i for i in range(9)})

TEMPLATE = '''import os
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
W = np.ones((HIDDEN, HIDDEN), np.float32)
table = []
for batch in BATCHES:
    X = np.ones((HIDDEN, batch), np.float32)
    table.append(f"{batch}:{2 * W.size * batch / median(lambda: W @ X) / peak:.3f}")
memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
print(f"chip cpu memory={memory:.1f} bandwidth={bandwidth/1e12:.5f} "
      f"fp32={peak/1e15:.7f} eff_compute={','.join(table)}")
'''
with open("bench.py", "w") as out:
    out.write(TEMPLATE.replace("HIDDEN", str(hidden)).replace("BATCHES", str(batches)))
