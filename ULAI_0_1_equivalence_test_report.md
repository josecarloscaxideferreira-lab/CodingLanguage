# ULAI 0.1 — Seed Equivalence Robustness Report

**Result: PASS**  
**Test execution:** 2027-01-02  
**Scope:** Seed-level strict structural equivalence only.

## Results

- 20/20 frozen contrast pairs reported non-equivalent.
- 40/40 expressions were reflexive (each expression equivalent to itself).
- 780/780 comparisons between distinct positions were symmetric.
- 64 transitivity implications arising among the 40 seed expressions held.
- 40/40 ASTs survived JSON parse/serialize/parse round-trip unchanged.
- Object key reordering was ignored as permitted.
- Alpha-renaming, double-negation elimination, and `And` operand reordering were not performed.
- Missing or extra fields were detected as structural differences by the hardened comparator.

There are 36 unique AST structures among the 40 corpus positions. Four pairs of positions intentionally reuse a baseline expression:

- `03B` and `04A` — Alice's belief in the door being open.
- `09A` and `12B` — Bob is permitted to open the door.
- `09B` and `11B` — Bob is obligated to open the door.
- `15A` and `16A` — sensor 17 asserts the door is open, observed.

These are shared contrast baselines, not accidental duplicates.

## Hardening finding

The supplied branch-based reference comparator can treat two malformed AST dictionaries as equivalent when they differ only in an unexamined extra field; it can also treat two equally incomplete dictionaries as equivalent. That does not invalidate the earlier seed result when Stage A validation is always run first, because Stage A rejects malformed structures. However, the comparator was hardened to recursively compare every JSON field, rejecting missing or extra fields while ignoring object key order.

## Files

- `ulai_equivalence.py` — hardened strict structural comparator.
- `test_ulai_equivalence.py` — executable unittest suite (11 tests).

## Boundaries

This report does not establish logical equivalence, predicate arity/sort correctness, temporal ontology correctness, JSON Schema meta-validation, concept mapping, or end-to-end interoperability between independent AI systems. Stage A validation remains a separate prerequisite for conformance checks.
