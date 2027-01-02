# ULAI 0.1 — Independent-Peer Structural Round-Trip Report

**Result: PASS (bounded structural experiment)**  
**Execution date:** 2027-01-02  
**Scope:** JSON transport, independent in-memory AST reconstruction, and exact structural preservation of the frozen ULAI 0.1 seed corpus.

## Implementation

- `ulai_peer.py` implements a separate immutable representation for JSON objects and arrays.
- The peer decodes ordinary JSON values into that representation and reconstructs ordinary JSON values without importing the reference equivalence checker or Stage A validator.
- `loss_report()` reports the complete AST as preserved when reconstruction is exact. Any mismatch is conservatively reported as `unresolved`; this experiment does not infer whether a mismatch is a semantic transformation or omission.
- `test_ulai_interop.py` sends the 40 expressions from the existing 20-contrast corpus through JSON serialization, peer decoding, and reconstruction. It then uses the existing strict comparator as an external check.

## Results

- 5/5 new independent-round-trip tests passed.
- 40/40 seed ASTs survived peer decode/reconstruction unchanged.
- 20/20 frozen contrast pairs remained structurally non-equivalent after exchange.
- 40/40 JSON transport round trips preserved the ASTs.
- A deliberately changed agent field was detected at `$.arg.agent` and reported as unresolved.
- Combined with the existing equivalence suite: 16/16 tests passed (5 new + 11 existing).

## Interpretation and limits

This establishes that a separately implemented peer representation can receive and reconstruct the current JSON AST without structural loss for the 40 seed expressions. It also shows that the 20 frozen distinctions remain distinguishable after this round trip.

It does **not** establish:

- independent implementations in different languages, organizations, or AI systems;
- semantic interpretation of predicates or concept identifiers;
- predicate arity/sort correctness or temporal ontology correctness;
- JSON Schema Draft 2020-12 meta-validation;
- semantic reconstruction from natural language;
- meaningful loss classification beyond exact structural mismatch;
- end-to-end Semantic Integrity for arbitrary ULAI expressions.

The next stronger test is a second implementation written independently (preferably in another language), using a separately specified AST contract, and exchanging a bounded set of expressions with this implementation.
