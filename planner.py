"""Check a .plan file: does each model fit, how long is prefill, how fast is decode?

Idealised roofline ESTIMATES, not bounds: peak chip figures (scaled by the
optional eff_bandwidth / eff_compute on a chip, default 1), perfect scaling
across chips, no network cost. All requests in a batch run together.
usage: python3 planner.py chips.plan serve.plan
"""
import math, sys
from ops import layer_ops, seconds as op_seconds

BITS = {"fp32": 32, "fp16": 16, "fp8": 8, "fp4": 4}
USABLE = 0.9                       # share of memory available for weights and cache

class PlanError(Exception):
    pass

def fields(words):
    out = {}
    for w in words:
        key, sep, value = w.partition("=")
        if not sep or key in out:
            raise PlanError(f"bad or repeated field: {w}")
        out[key] = value
    return out

def number(d, key, whole=False, default=None):
    if key not in d and default is not None:
        return default
    if key not in d:
        raise PlanError(f"missing field: {key}")
    try:
        v = float(d[key])
    except ValueError:
        raise PlanError(f"{key} is not a number: {d[key]}")
    if not (math.isfinite(v) and v > 0) or (whole and v != int(v)):
        raise PlanError(f"{key} must be a positive {'whole ' if whole else ''}number")
    return int(v) if whole else v

def efficiency(chip, batch):
    """eff_compute is one number, or a measured table such as 1:0.05,8:0.2"""
    text = chip.get("eff_compute", "1")
    if ":" not in text:
        return number(chip, "eff_compute", default=1.0)
    try:
        table = sorted((math.log2(int(b)), float(e)) for b, e in (p.split(":") for p in text.split(",")))
    except ValueError:
        raise PlanError(f"bad eff_compute table: {text}")
    if not all(math.isfinite(e) and e > 0 for _, e in table):
        raise PlanError("eff_compute values must be positive numbers")
    x = math.log2(batch)
    if not table[0][0] <= x <= table[-1][0]:
        raise PlanError(f"batch {batch} is outside the measured eff_compute table")
    for (x0, e0), (x1, e1) in zip(table, table[1:]):
        if x0 <= x <= x1:
            return e0 + (e1 - e0) * (x - x0) / (x1 - x0)
    return table[0][1]

def plan(model, chip, s):
    w_fmt, c_fmt = s.get("weights"), s.get("cache")
    if w_fmt not in BITS or c_fmt not in BITS:
        raise PlanError("weights and cache must each be fp32, fp16, fp8 or fp4")
    if w_fmt not in chip:
        raise PlanError(f"no {w_fmt} speed listed for this chip")
    batch, prompt, output = (number(s, k, whole=True) for k in ("batch", "prompt", "output"))
    params = number(model, "params")
    layers, kv_heads, dim = (number(model, k, whole=True) for k in ("layers", "kv_heads", "head_dim"))
    query_heads = number(model, "heads", whole=True, default=kv_heads)
    attn = 4 * layers * query_heads * dim       # attention FLOPs per new token, per cached token
    weights = params * BITS[w_fmt] / 8
    per_token = 2 * layers * kv_heads * dim * BITS[c_fmt] / 8      # cache bytes per token
    peak = weights + batch * per_token * (prompt + output)      # must fit
    chips = math.ceil(peak / (number(chip, "memory") * 1e9 * USABLE))
    bandwidth = number(chip, "bandwidth") * 1e12 * chips * number(chip, "eff_bandwidth", default=1.0)
    flops = number(chip, w_fmt) * 1e15 * chips * efficiency(chip, batch)

    def seconds(bytes_moved, ops):      # slower of memory and arithmetic
        t_mem, t_comp = bytes_moved / bandwidth, ops / flops
        return max(t_mem, t_comp), "memory" if t_mem > t_comp else "compute"

    prefill, _ = seconds(weights + batch * per_token * prompt,
                         batch * prompt * (2 * params + attn * prompt / 2))
    context = prompt + output / 2                         # average while decoding
    step, limit = seconds(weights + batch * per_token * context,
                          batch * (2 * params + attn * context))
    per_op = ""
    if "ffn" in model:                  # second estimate: add up each operation's own limit
        ops = layer_ops(query_heads * dim, number(model, "ffn", whole=True), query_heads, kv_heads,
                        dim, context, batch, BITS[w_fmt] / 8, BITS[c_fmt] / 8)
        t = layers * sum(op_seconds(o, bandwidth, flops) for o in ops.values())
        per_op = f"  per-op {batch/t:>11,.0f} tok/s"
    return (f"{peak/1e9:6.1f} GB chips={chips:<4} prefill {prefill*1e3:8.2f} ms  "
            f"decode {batch/step:>11,.0f} tok/s ({limit})  total {prefill + (output - 1)*step:6.2f} s{per_op}")

def main(paths):
    models, chips, serves, errors = {}, {}, [], 0
    for path in paths:
        for n, line in enumerate(open(path), 1):
            words = line.split("#")[0].split()
            if not words:
                continue
            try:
                if words[0] in ("model", "chip") and len(words) > 1:
                    table = models if words[0] == "model" else chips
                    if words[1] in table:
                        raise PlanError(f"{words[1]} is defined twice")
                    table[words[1]] = fields(words[2:])
                elif words[0] == "serve" and len(words) > 3 and words[2] == "on":
                    serves.append((path, n, words[1], words[3], fields(words[4:])))
                else:
                    raise PlanError("cannot read this statement")
            except PlanError as e:
                errors += 1
                print(f"error {path}:{n}: {e}")
    for path, n, model, chip, s in serves:     # after loading, so file order is free
        try:
            if model not in models or chip not in chips:
                raise PlanError(f"unknown model or chip: {model} on {chip}")
            result = plan(models[model], chips[chip], s)
            print(f"{model} on {chip:10} {s['weights']} {result}")
        except PlanError as e:
            errors += 1
            print(f"error {path}:{n}: {e}")
    return 1 if errors else 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
