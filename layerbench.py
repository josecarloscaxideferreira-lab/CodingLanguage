"""Time each operation in ONE decode-step layer, at the shapes in a .plan file (CPU, float32).
usage: python3 layerbench.py serve.plan [batch ...]      (default 1 8)

Weights are views into one shared buffer to save memory. Kernels are plain NumPy.
"""
import os, sys
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import time
import numpy as np
from planner import fields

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

big = noise(50_000_000)
bandwidth = big.nbytes / median(big.sum)
sq = noise(1500, 1500)
peak = 2 * 1500**3 / median(lambda: sq @ sq)
del big
print(f"# H={H} ffn={ffn} context={L}  bandwidth={bandwidth/1e9:.1f} GB/s  peak={peak/1e9:.0f} GFLOPS")

for B in [int(a) for a in sys.argv[2:]] or [1, 8]:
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

    def matmul(a, w):                      # (function, FLOPs, bytes read)
        return (lambda: a @ w), 2 * B * w.shape[0] * w.shape[1], w.nbytes

    ops = {
        "norms":     ((lambda: (rmsnorm(x), rmsnorm(x))), 8 * B * H, 2 * x.nbytes),
        "qkv":       matmul(x, W[:, :qkv_cols]),
        "attention": (attention, B * 4 * heads * dim * L, K.nbytes + V.nbytes),
        "out_proj":  matmul(x, W[:, :H]),
        "ffn_up":    matmul(x, W),
        "ffn_gate":  matmul(x, W),
        "activation":((lambda: y * y), B * ffn, 2 * y.nbytes),
        "ffn_down":  matmul(y, W.T),
    }
    total = estimate = 0
    print(f"\nbatch={B}\n{'op':11}{'ms':>9}{'GFLOPS':>8}{'GB/s':>7}{'meas/est':>10}")
    for name, (f, flops, moved) in ops.items():
        t, e = median(f), max(moved / bandwidth, flops / peak)
        total += t; estimate += e
        print(f"{name:11}{t*1e3:9.2f}{flops/t/1e9:8.1f}{moved/t/1e9:7.1f}{t/e:10.2f}")
    print(f"layer total {total*1e3:.1f} ms, roofline estimate {estimate*1e3:.1f} ms, ratio {total/estimate:.2f}")
