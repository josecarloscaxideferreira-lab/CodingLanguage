"""Time each operation in ONE decode-step layer, at the shapes in a .plan file (CPU, float32).
usage: python3 layerbench.py serve.plan [batch ...]      (default 1 8)

Weights are views into one shared buffer to save memory. Kernels are plain NumPy.
"""
import json, os, sys
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import time
import numpy as np
from planner import fields
from ops import layer_ops, seconds

model = serve = None
for line in open(sys.argv[1]):
    words = line.split("#")[0].split()
    if words[:1] == ["model"]:
        model = fields(words[2:])
    elif words[:1] == ["serve"] and serve is None:
        serve = fields(words[4:])
heads, kvh, dim, ffn = (int(model[k]) for k in ("heads", "kv_heads", "head_dim", "ffn"))
H, L = heads * dim, int(serve["prompt"]) + int(serve["output"]) // 2
group = heads // kvh
rng = np.random.default_rng(0)

def noise(*shape):
    return rng.random(shape, np.float32) * 0.01

W = noise(H, ffn)

def median(f, n=5):
    f()
    times = []
    for _ in range(n):
        t = time.perf_counter(); f(); times.append(time.perf_counter() - t)
    return sorted(times)[n // 2]

def rmsnorm(x):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)

def bandwidth_tests():                  # take the fastest way of streaming memory
    big = noise(50_000_000); out = np.empty_like(big)
    v = noise(ffn)
    found = {"sum": big.nbytes / median(big.sum),
             "copy": 2 * big.nbytes / median(lambda: np.copyto(out, big)),
             "matvec": W.nbytes / median(lambda: W @ v)}
    return found

found = bandwidth_tests()
bandwidth = max(found.values())
sq = noise(1500, 1500)
peak = 2 * 1500**3 / median(lambda: sq @ sq)
print("# bandwidth GB/s: " + "  ".join(f"{k}={v/1e9:.1f}" for k, v in found.items()))
print(f"# H={H} ffn={ffn} context={L}  peak={peak/1e9:.0f} GFLOPS")

args = sys.argv[2:]
mode, path = (args[0], args[1]) if args[:1] in (["--save"], ["--check"]) else (None, None)
saved = json.load(open(path)) if mode == "--check" else {}
for B in [int(a) for a in args[2 if mode else 0:]] or [1, 8]:
    x, y = noise(B, H), noise(B, ffn)
    q = noise(B, heads, dim)
    K, V = noise(B, kvh, L, dim), noise(B, kvh, L, dim)
    qkv_cols = H + 2 * kvh * dim

    def attention():                       # read the KV cache, softmax, weighted sum
        for b in range(B):
            for g in range(kvh):
                s = q[b, g*group:(g+1)*group] @ K[b, g].T / dim**0.5
                s -= s.max(-1, keepdims=True)
                np.exp(s, out=s)
                s /= s.sum(-1, keepdims=True)
                s @ V[b, g]

    costs = layer_ops(H, ffn, heads, kvh, dim, L, B, 4, 4)
    run = {
        "norms": lambda: (rmsnorm(x), rmsnorm(x)),
        "qkv": lambda: x @ W[:, :qkv_cols],
        "attention": attention,
        "out_proj": lambda: x @ W[:, :H],
        "ffn_up": lambda: x @ W,
        "ffn_gate": lambda: x @ W,
        "activation": lambda: y * y,
        "ffn_down": lambda: y @ W.T,
    }
    times = {name: median(f) for name, f in run.items()}
    total = sum(times.values())
    ideal = sum(seconds(c, bandwidth, peak) for c in costs.values())
    print(f"batch={B}: measured {total*1e3:.0f} ms, per-op peak estimate {ideal*1e3:.0f} ms ({ideal/total-1:+.0%})")
    if mode == "--save":                 # achieved speed of each operation
        saved[str(B)] = {n: costs[n][0] / t for n, t in times.items()}
        json.dump(saved, open(path, "w"))
    if mode == "--check":                # predict from an EARLIER run, per operation
        ns = sorted(int(n) for n in saved)
        x_ = np.log2(ns)
        pred = {n: costs[n][0] / np.interp(np.log2(B), x_, [saved[str(k)][n] for k in ns]) for n in run}
        t = sum(pred.values())
        worst = max(run, key=lambda n: abs(pred[n] - times[n]))
        note = "" if ns[0] <= B <= ns[-1] else " (outside calibration)"
        print(f"  calibrated {t*1e3:.0f} ms ({t/total-1:+.0%}), largest miss: {worst}{note}")
