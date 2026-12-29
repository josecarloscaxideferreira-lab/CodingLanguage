"""Check a .plan file: does each model fit its chip, and what limits decoding speed?

The numbers are UPPER BOUNDS from a simple model: peak chip figures, perfect
scaling across chips, no network cost, every decode step rereads weights once
and each request's full cache.   usage: python3 planner.py chips.plan serve.plan
"""
import math, sys

BITS = {"fp16": 16, "fp8": 8, "fp4": 4}
USABLE = 0.9                       # share of memory available for weights and cache

class PlanError(Exception):
    pass

def fields(words):
    return dict(w.split("=", 1) for w in words)

def plan(model, chip, s):
    for fmt in (s["weights"], s["cache"]):
        if fmt not in BITS:
            raise PlanError(f"unknown number format {fmt}")
    if s["weights"] not in chip:
        raise PlanError(f"no {s['weights']} speed listed for this chip")
    batch, prompt, output = (int(s[k]) for k in ("batch", "prompt", "output"))
    params = float(model["params"])
    weights = params * BITS[s["weights"]] / 8
    per_request = (2 * int(model["layers"]) * int(model["kv_heads"]) * int(model["head_dim"])
                   * (prompt + output) * BITS[s["cache"]] / 8)
    total = weights + batch * per_request
    chips = math.ceil(total / (float(chip["memory"]) * 1e9 * USABLE))
    bandwidth = float(chip["bandwidth"]) * 1e12 * chips
    flops = float(chip[s["weights"]]) * 1e15 * chips
    t_memory = total / bandwidth
    t_compute = batch * 2 * params / flops
    return (f"{total/1e9:6.1f} GB  chips={chips:<4} limit={'memory' if t_memory > t_compute else 'compute':7} "
            f"<= {batch / max(t_memory, t_compute):,.0f} tokens/s")

def main(paths):
    models, chips, errors = {}, {}, 0
    for path in paths:
        for n, line in enumerate(open(path), 1):
            words = line.split("#")[0].split()
            if not words:
                continue
            try:
                kind = words[0]
                if kind == "model":
                    models[words[1]] = fields(words[2:])
                elif kind == "chip":
                    chips[words[1]] = fields(words[2:])
                elif kind == "serve" and words[2] == "on":
                    label = f"{words[1]} on {words[3]:10} {fields(words[4:])['weights']}"
                    print(f"{label:30}", end=" ")
                    print(plan(models[words[1]], chips[words[3]], fields(words[4:])))
                else:
                    raise PlanError(f"unknown statement {kind}")
            except (PlanError, KeyError, ValueError, IndexError) as e:
                errors += 1
                print(f"error {path}:{n}: {e}")
    return 1 if errors else 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
