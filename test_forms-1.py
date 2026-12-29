"""Five model blocks written two ways: Python with op.*, and the short form.

python3 test_forms.py               check my versions and compare sizes
python3 test_forms.py prompts       print the prompts to give a fresh model
python3 test_forms.py score DIR     grade answers saved as DIR/<block>.<py|short>.txt
                                    (this EXECUTES them: only do that in a sandbox)
"""
import pathlib, re, sys, types
import numpy as np

def norm(a): return a / np.sqrt((a * a).mean(-1, keepdims=True) + 1e-5)
def silu(a): return a / (1 + np.exp(-a))
def relu(a): return np.maximum(a, 0)
def smax(a):
    e = np.exp(a - a.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)
def t(a): return np.swapaxes(a, -1, -2)
OPS = dict(norm=norm, silu=silu, relu=relu, smax=smax, t=t, matmul=np.matmul)

# name: (task, inputs, Python body, short body). The last line of a short body is the result.
BLOCKS = {
 "ffn": ("Normalise x, apply a SiLU-gated feed-forward (weights gate, up, down), add x.",
   {"x": (4, 8), "gate": (8, 16), "up": (8, 16), "down": (16, 8)},
   "n = op.norm(x)\ng = op.silu(op.matmul(n, gate))\nu = op.matmul(n, up)\nreturn x + op.matmul(g * u, down)",
   "n = norm(x)\ny = x + (silu(n @ gate) * (n @ up)) @ down"),
 "mlp": ("Normalise x, multiply by w1, ReLU, multiply by w2.",
   {"x": (4, 8), "w1": (8, 16), "w2": (16, 8)},
   "h = op.relu(op.matmul(op.norm(x), w1))\nreturn op.matmul(h, w2)",
   "y = relu(norm(x) @ w1) @ w2"),
 "attention": ("Single-head attention: q, k, v from x with wq, wk, wv; scale by 1/sqrt(8); output through wo.",
   {"x": (5, 8), "wq": (8, 8), "wk": (8, 8), "wv": (8, 8), "wo": (8, 8)},
   "q = op.matmul(x, wq)\nk = op.matmul(x, wk)\nv = op.matmul(x, wv)\n"
   "a = op.smax(op.matmul(q, op.t(k)) / 8 ** 0.5)\nreturn op.matmul(op.matmul(a, v), wo)",
   "a = smax((x @ wq) @ t(x @ wk) / 8 ** 0.5)\ny = a @ (x @ wv) @ wo"),
 "moe": ("Two experts e1 and e2 (linear), mixed per row by softmax(x @ router).",
   {"x": (4, 8), "router": (8, 2), "e1": (8, 8), "e2": (8, 8)},
   "p = op.smax(op.matmul(x, router))\n"
   "return p[:, :1] * op.matmul(x, e1) + p[:, 1:] * op.matmul(x, e2)",
   "p = smax(x @ router)\ny = p[:, :1] * (x @ e1) + p[:, 1:] * (x @ e2)"),
 "residual": ("Apply two normalise-then-linear steps (w1, w2), each with a residual connection.",
   {"x": (4, 8), "w1": (8, 8), "w2": (8, 8)},
   "h = x + op.matmul(op.norm(x), w1)\nreturn h + op.matmul(op.norm(h), w2)",
   "h = x + norm(x) @ w1\ny = h + norm(h) @ w2"),
}

def source(name, form, body):
    args = ", ".join(BLOCKS[name][1])
    if form == "py":
        return f"def {name}(op, {args}):\n    " + body.replace("\n", "\n    ")
    return f"@{name}({args})\n{body}"

def run(name, form, text):
    rng = np.random.default_rng(0)
    vals = {k: rng.standard_normal(s) for k, s in BLOCKS[name][1].items()}
    if form == "py":
        ns = {}
        exec(text, ns)
        return ns[name](types.SimpleNamespace(**OPS), **vals)
    head, *lines = text.strip().splitlines()
    ns, last = {**OPS, **vals}, None
    for line in lines:
        if line.strip():
            last = line.split("=")[0].strip()
            exec(line.strip(), ns)
    return ns[last]

def reference(name):
    return run(name, "py", source(name, "py", BLOCKS[name][2]))

def size(text):                       # rough lexical count, NOT model tokens
    return len(re.findall(r"\w+|[^\w\s]|\n", text))

def check(name, form, text):
    try:
        return np.allclose(run(name, form, text), reference(name))
    except Exception:
        return False

mode = sys.argv[1] if len(sys.argv) > 1 else "compare"
if mode == "prompts":
    example = {f: source("mlp", f, BLOCKS["mlp"][2 if f == "py" else 3]) for f in ("py", "short")}
    for name, (task, shapes, *_) in BLOCKS.items():
        if name == "mlp":
            continue                  # used as the worked example
        for f in ("py", "short"):
            print(f"===== {name}.{f}.txt\nExample ({BLOCKS['mlp'][0]})\n{example[f]}\n\n"
                  f"Ops: {', '.join(OPS)}. Now write `{name}` in the same form, code only.\n"
                  f"Task: {task}\nArguments and shapes: {shapes}\n")
elif mode == "score":
    for name in BLOCKS:
        for f in ("py", "short"):
            p = pathlib.Path(sys.argv[2], f"{name}.{f}.txt")
            if p.exists():
                text = p.read_text()
                print(f"{name:10}{f:6} {'pass' if check(name, f, text) else 'FAIL'}  size {size(text)}")
else:
    totals = [0, 0]
    print(f"{'block':10}{'python':>8}{'short':>7}  both correct")
    for name, (_, _, py, short) in BLOCKS.items():
        texts = source(name, "py", py), source(name, "short", short)
        s = [size(x) for x in texts]
        totals = [a + b for a, b in zip(totals, s)]
        print(f"{name:10}{s[0]:8}{s[1]:7}  {all(check(name, f, x) for f, x in zip(('py','short'), texts))}")
    print(f"{'total':10}{totals[0]:8}{totals[1]:7}  short is {1 - totals[1]/totals[0]:.0%} smaller")
