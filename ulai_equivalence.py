"""ULAI 0.1 seed-level strict structural equivalence.

This module assumes callers have separately run Stage A validation when they
need conformance checking. The comparator itself compares every JSON AST field:
object key order is ignored, while missing/extra keys, list order, values,
operators, scopes, agents, variables, provenance and temporal arguments matter.
No logical inference or semantic normalization is performed.
"""
from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class EquivalenceResult:
    equivalent: bool
    reason: str = ""
    path: str = "$"

    def __repr__(self) -> str:
        status = "EQUIVALENT" if self.equivalent else "NON-EQUIVALENT"
        return f"{status} at {self.path}: {self.reason}" if self.reason else status


def _compare(a: Any, b: Any, path: str = "$") -> EquivalenceResult:
    """Compare JSON-compatible AST values without semantic normalization."""
    if type(a) is not type(b):
        return EquivalenceResult(
            False,
            f"Type mismatch: {type(a).__name__} vs {type(b).__name__}",
            path,
        )

    if isinstance(a, dict):
        keys_a, keys_b = set(a), set(b)
        if keys_a != keys_b:
            missing_from_b = sorted(keys_a - keys_b)
            missing_from_a = sorted(keys_b - keys_a)
            return EquivalenceResult(
                False,
                f"Object fields differ (missing from right: {missing_from_b}; "
                f"missing from left: {missing_from_a})",
                path,
            )
        for key in sorted(keys_a):
            result = _compare(a[key], b[key], f"{path}.{key}")
            if not result.equivalent:
                return result
        return EquivalenceResult(True)

    if isinstance(a, list):
        if len(a) != len(b):
            return EquivalenceResult(
                False, f"List length differs: {len(a)} vs {len(b)}", path
            )
        for index, (left, right) in enumerate(zip(a, b)):
            result = _compare(left, right, f"{path}[{index}]")
            if not result.equivalent:
                return result
        return EquivalenceResult(True)

    if a != b:
        return EquivalenceResult(False, f"Value differs: {a!r} vs {b!r}", path)
    return EquivalenceResult(True)


def expressions_equivalent(a: Any, b: Any) -> EquivalenceResult:
    """Strict structural equivalence for ULAI 0.1; no logical normalization."""
    return _compare(a, b)
