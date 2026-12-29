"""Run, count or time the block in ffn.lisp. CPU, float32, random weights.
usage: python3 ffn.py calibrate 1 8 48      then, separately:  python3 ffn.py check 1 8 12 24 48
"""
import os, sys
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import json, time
import numpy as np
from lang import interpret

H, FFN = 8192, 28672
SHAPES = {"up": (H, FFN), "gate": (H, FFN), "down": (FFN, H)}

def program(handler_clauses, x, prims):
    block = open(os.path.join(os.path.dirname(__file__), "ffn.lisp")).read()
    call = f"(handle (ffn-block (input)) {handler_clauses})"
    return interpret(block + call, {"input": lambda: x, **prims})

# The same clauses serve all three meanings; only the functions behind them change.
CLAUSES = """
  (norm (a resume) (resume (do-norm a)))
  (matmul (a w resume) (resume (do-matmul a w)))
  (gated (a b resume) (resume (do-gated a b)))
  (add (a b resume) (resume (do-add a b)))
"""

def kernels(weights):
    def norm(a):
        return a / np.sqrt((a * a).mean(-1, keepdims=True) + 1e-5)
    return {"do-norm": norm,
            "do-matmul": lambda a, w: a @ weights[w],
            "do-gated": lambda a, b: a / (1 + np.exp(-a)) * b,
            "do-add": lambda a, b: a + b}

def count(batch):
    """Run the program on SHAPES instead of numbers: (label, flops, bytes) per operation."""
    log = []
    def note(label, out, flops, values):
        log.append((label, flops, 4 * values))
        return out
    def size(s):
        return s[0] * s[1]
    def matmul(a, w):
        rows, cols = SHAPES[w]
        assert a[1] == rows, f"shape mismatch at {w}"
        return note(w, (a[0], cols), 2 * a[0] * rows * cols, rows * cols)
    program(CLAUSES, (batch, H), {
        "do-norm": lambda a: note("norm", a, 4 * size(a), 2 * size(a)),
        "do-matmul": matmul,
        "do-gated": lambda a, b: note("gated", a, 4 * size(a), 3 * size(a)),
        "do-add": lambda a, b: note("add", a, size(a), 3 * size(a))})
    return log

def timed(batch, weights, x, n=5):
    """Run for real, timing each operation (median of n after one warm-up)."""
    times, labels = [], [c[0] for c in count(batch)]
    def wrap(f):
        def g(*args):
            out = f(*args)
            t = []
            for _ in range(n):
                s = time.perf_counter(); f(*args); t.append(time.perf_counter() - s)
            times.append(sorted(t)[n // 2])
            return out
        return g
    out = program(CLAUSES, x, {k: wrap(f) for k, f in kernels(weights).items()})
    return out, dict(zip(labels, times))

if __name__ == "__main__":
    mode, batches = sys.argv[1], [int(a) for a in sys.argv[2:]]
    rng = np.random.default_rng(0)
    buf = rng.random((H, FFN), np.float32) * 0.001          # one buffer shared by all weights
    weights = {"up": buf, "gate": buf, "down": buf.T}
    saved = {} if mode == "calibrate" else json.load(open("ffn_calib.json"))
    for b in batches:
        x = rng.random((b, H), np.float32)
        out, times = timed(b, weights, x)
        costs = {name: flops for name, flops, _ in count(b)}
        total = sum(times.values())
        if mode == "calibrate":
            saved[str(b)] = {k: costs[k] / t for k, t in times.items()}
            print(f"batch {b:3}: measured {total*1e3:.0f} ms")
        else:
            ns = sorted(int(k) for k in saved)
            pred = sum(costs[k] / np.interp(np.log2(b), np.log2(ns), [saved[str(n)][k] for n in ns])
                       for k in times)
            print(f"batch {b:3}: measured {total*1e3:5.0f} ms  predicted {pred*1e3:5.0f} ms  "
                  f"({pred/total-1:+.0%}){'' if str(b) in saved else '  holdout'}")
    if mode == "calibrate":
        json.dump(saved, open("ffn_calib.json", "w"))
    else:                                                   # does the language compute the right thing?
        h = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)
        u = h @ buf
        ref = x + (u / (1 + np.exp(-u)) * u) @ buf.T
        print("output matches plain NumPy:", bool(np.allclose(out, ref)))
