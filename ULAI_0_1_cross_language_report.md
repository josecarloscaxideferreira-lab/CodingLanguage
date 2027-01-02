# ULAI 0.1 — Cross-language exchange report

**Execution date:** 2027-01-02  
**Scope:** Structural JSON interchange between the existing Python implementation and a separately implemented JavaScript peer (Node.js v22.16.0).

## Measured results

- Existing Python reference and peer suite: 16 tests passed.
- New Python-to-JavaScript exchange suite: 3 tests passed.
- Combined suite: **19 tests passed**.
- JavaScript peer reconstructed all 40 serialized AST expressions.
- All 20 frozen contrast pairs remained distinct after exchange.
- The JavaScript peer reported no structural loss for the unmodified corpus.
- A deliberately changed agent value was preserved by the receiving peer; comparison with the sender's original expression detected the changed result.

## Implementation boundary

The JavaScript peer is separately implemented and does not import Python code. The Python test harness launches it as a separate process and exchanges JSON over stdin/stdout. This establishes cross-language structural serialization and reconstruction for the current corpus.

It does **not** establish semantic interpretation of predicates, independent agreement about real-world referents, predicate arity or sort validation, temporal ontology validation, JSON Schema meta-validation, or a complete semantic loss-report protocol. The receiver's local report checks its own reconstruction against the value it received. The sender must compare the returned expression with the originally sent expression to detect a changed round trip.

## Reproduction

Run from this directory:

```bash
python -m unittest -v
```

Requires Python 3 and Node.js. No third-party packages are required.

## Files

- `ulai_peer_b.js` — JavaScript receiver/reconstructor.
- `test_ulai_cross_language.py` — Python-driven cross-language tests.
- `ulai_peer.py` and `test_ulai_interop.py` — prior Python peer experiment.
- `ulai_equivalence.py` and `test_ulai_equivalence.py` — strict structural comparator and seed tests.
- `ulai_0_1_seed20_serialized.json` — frozen 20-contrast corpus.
