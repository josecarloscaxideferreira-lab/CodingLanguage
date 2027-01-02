"""Independent ULAI JSON peer used for a bounded 0.1 round-trip experiment.

This module intentionally does not import the reference comparator or validator.
It preserves the JSON AST structure; it does not interpret predicate meanings.
"""
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ObjectValue:
    fields: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class ArrayValue:
    items: tuple[Any, ...]


def decode_json_value(value: Any) -> Any:
    """Decode JSON data into this peer's independent immutable value model."""
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("JSON object keys must be strings")
        return ObjectValue(tuple(
            (key, decode_json_value(value[key])) for key in sorted(value)
        ))
    if isinstance(value, list):
        return ArrayValue(tuple(decode_json_value(item) for item in value))
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise TypeError(f"Unsupported non-JSON value: {type(value).__name__}")


def encode_json_value(value: Any) -> Any:
    """Reconstruct ordinary JSON-compatible values from the peer model."""
    if isinstance(value, ObjectValue):
        return {key: encode_json_value(item) for key, item in value.fields}
    if isinstance(value, ArrayValue):
        return [encode_json_value(item) for item in value.items]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise TypeError(f"Unsupported peer value: {type(value).__name__}")


def _first_difference(left: Any, right: Any, path: str = "$") -> str | None:
    """Find a type-sensitive JSON difference; object key order is irrelevant."""
    if type(left) is not type(right):
        return path
    if isinstance(left, dict):
        if set(left) != set(right):
            return path
        for key in sorted(left):
            found = _first_difference(left[key], right[key], f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(left, list):
        if len(left) != len(right):
            return path
        for index, (a, b) in enumerate(zip(left, right)):
            found = _first_difference(a, b, f"{path}[{index}]")
            if found:
                return found
        return None
    return None if left == right else path


def loss_report(source: Any, reconstructed: Any) -> dict[str, list[str]]:
    """Report whether a reconstruction preserves the source JSON AST exactly.

    This structural experiment cannot classify semantic transformations; any
    mismatch is therefore conservatively marked unresolved.
    """
    difference = _first_difference(source, reconstructed)
    if difference is None:
        return {
            "preserved": ["complete AST structure and all JSON values"],
            "transformed": [], "omitted": [], "unresolved": [],
        }
    return {
        "preserved": [], "transformed": [], "omitted": [],
        "unresolved": [f"structural difference at {difference}"],
    }


def exchange(expression: Any) -> tuple[Any, dict[str, list[str]]]:
    """Run one sender-to-peer-to-reconstruction exchange and report loss."""
    try:
        reconstructed = encode_json_value(decode_json_value(expression))
    except (TypeError, ValueError) as exc:
        return None, {
            "preserved": [], "transformed": [], "omitted": [],
            "unresolved": [f"$: exchange failed ({exc})"],
        }
    return reconstructed, loss_report(expression, reconstructed)
