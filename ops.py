"""One description of a decode-step layer, shared by planner.py and layerbench.py."""

def layer_ops(H, ffn, heads, kv_heads, dim, context, batch, w_bytes, a_bytes):
    """name -> (arithmetic operations, bytes moved) for ONE layer at one decode step."""
    def mm(cols):
        return 2 * batch * H * cols, H * cols * w_bytes
    cache = 2 * batch * kv_heads * context * dim * a_bytes
    return {
        "norms":      (8 * batch * H, 4 * batch * H * a_bytes),
        "qkv":        mm(H + 2 * kv_heads * dim),
        "attention":  (4 * batch * heads * context * dim, cache),
        "out_proj":   mm(H),
        "ffn_up":     mm(ffn),
        "ffn_gate":   mm(ffn),
        "activation": (batch * ffn, 2 * batch * ffn * a_bytes),
        "ffn_down":   mm(ffn),
    }

def seconds(op, bandwidth, speed):
    flops, moved = op
    return max(moved / bandwidth, flops / speed)
