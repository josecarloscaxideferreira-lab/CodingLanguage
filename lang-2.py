"""A tiny s-expression language with real, multi-shot delimited continuations.

User forms: (fn (args) body)  (def name expr)  (if c a b)  (do e...)
       (perform op e...)
       (handle expr (op (params... resume) body) ...)
The interpreter is in continuation-passing style, so "the rest of the program"
is always an ordinary function that can be called zero, one or many times.
"""
import math, operator as op, re, sys

def parse(src):
    toks = [t for t in re.findall(r'"(?:\\.|[^"\\])*"|;.*|\(|\)|[^\s()";]+', src) if t[0] != ";"]
    def read():
        t = toks.pop(0)
        if t == "(":
            out = []
            while toks[0] != ")":
                out.append(read())
            toks.pop(0)
            return out
        if t[0] == '"':
            return Str(re.sub(r"\\(.)", r"\1", t[1:-1]))
        return int(t) if re.fullmatch(r"-?\d+", t) else t
    forms = []
    while toks:
        forms.append(read())
    return forms

class Str(str):                    # a string literal, as opposed to a variable name
    pass

def perform(op, args):             # hand (op, args, resume) to the nearest handler
    return [["fn", ["%a"], ["shift", "%k", ["fn", ["%h"],
              ["%h", op, "%a", ["fn", ["%v"], [["%k", "%v"], "%h"]]]]]], args]

def handle(body, clauses):
    dispatch = ["%resume", perform("%op", "%args")]     # no match: forward outward
    for name, params, clause in reversed(clauses):
        vals, rest = [], "%args"
        for _ in params[:-1]:
            vals.append(["head", rest])
            rest = ["tail", rest]
        call = [["fn", params, clause], *vals, "%resume"]
        dispatch = ["if", ["=", "%op", Str(name)], call, dispatch]
    return [["reset", [["fn", ["%r"], ["fn", ["%h"], "%r"]], body]],
            ["fn", ["%op", "%args", "%resume"], dispatch]]

def check(x):                      # shift/reset are internal: they would cut off handlers
    if isinstance(x, list) and x:
        if x[0] in ("shift", "reset"):
            raise SyntaxError(f"use handle/perform instead of {x[0]}")
        for e in x:
            check(e)

def desugar(x):
    if not isinstance(x, list) or not x:
        return x
    if x[0] == "perform":
        return perform(Str(x[1]), ["list", *map(desugar, x[2:])])
    if x[0] == "handle":
        return handle(desugar(x[1]), [(c[0], c[1], desugar(c[2])) for c in x[2:]])
    return [desugar(e) for e in x]

def top(x):                        # root handler: report operations nobody handled
    if isinstance(x, list) and x[0] == "def":
        return ["def", x[1], top(x[2])]
    return [["reset", [["fn", ["%r"], ["fn", ["%h"], "%r"]], x]],
            ["fn", ["%op", "%args", "%resume"], ["unhandled", "%op"]]]

class Bounce:                      # a pending step, so loops don't grow Python's stack
    def __init__(self, f, *a): self.f, self.a = f, a

def run(step):
    while isinstance(step, Bounce):
        step = step.f(*step.a)
    return step

def ev(x, env, k):
    if isinstance(x, (int, Str)): return Bounce(k, x)
    if isinstance(x, str): return Bounce(k, env[x])
    head = x[0]
    if head == "fn":
        _, params, body = x
        return Bounce(k, lambda args, k2: ev(body, env.new_child(dict(zip(params, args))), k2))
    if head == "def":
        def bind(v):
            env[x[1]] = v
            return Bounce(k, v)
        return ev(x[2], env, bind)
    if head == "if":
        return ev(x[1], env, lambda c: ev(x[2] if c else x[3], env, k))
    if head == "do":
        def seq(i):
            if i == len(x) - 1: return ev(x[i], env, k)
            return ev(x[i], env, lambda _: seq(i + 1))
        return seq(1)
    if head == "reset":            # run the body with an empty continuation
        return Bounce(k, run(ev(x[1], env, lambda v: v)))
    if head == "shift":            # hand the continuation to the program as a function
        resume = lambda args, k2: Bounce(k2, run(Bounce(k, args[0])))
        return ev(x[2], env.new_child({x[1]: resume}), lambda v: v)
    def apply(vals, i):
        if i == len(x): return Bounce(vals[0], vals[1:], k)
        return ev(x[i], env, lambda v: apply(vals + [v], i + 1))
    return apply([], 0)

def prim(f): return lambda args, k: Bounce(k, f(*args))

def unhandled(op):
    raise RuntimeError(f"unhandled effect: {op}")

def show(v):
    print(v)
    return v

def interpret(src):
    from collections import ChainMap
    env = ChainMap({n: prim(f) for n, f in {
        "+": op.add, "-": op.sub, "*": op.mul, "=": op.eq, "<=": op.le,
        "print": show, "unhandled": unhandled, "list": lambda *a: list(a), "empty": lambda: [],
        "cons": lambda a, b: [a] + b, "head": lambda a: a[0], "tail": lambda a: a[1:],
        "concat": op.add, "null?": lambda a: not a}.items()})
    result = None
    for form in parse(src):
        check(form)
        result = run(ev(top(desugar(form)), env, lambda v: v))
    return result

DEMO = """
(def flatmap (fn (f xs)
  (if (null? xs) (empty)
      (concat (f (head xs)) (flatmap f (tail xs))))))
(def range (fn (a b) (if (<= a b) (cons a (range (+ a 1) b)) (empty))))

; non-determinism, as an effect with an ordinary handler
(def search (fn (x y z)
  (if (= (+ (* x x) (* y y)) (* z z))
      (if (<= x y) (list (list x y z)) (empty))
      (empty))))

(handle
  (search (perform choose (range 1 19))
          (perform choose (range 1 19))
          (perform choose (range 1 19)))
  (choose (xs resume) (flatmap resume xs)))
"""

if __name__ == "__main__":
    sys.setrecursionlimit(10000)
    result = interpret(open(sys.argv[1]).read() if len(sys.argv) > 1 else DEMO)
    if len(sys.argv) == 1:
        print(result)
