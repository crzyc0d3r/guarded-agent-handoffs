"""Shared strict input validation helpers for practical use cases."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


def require_non_bool_int(
    value: Any,
    name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Validate that value is an exact int (excluding bool and IntEnum) within bounds."""
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def require_bool(value: Any, name: str) -> bool:
    """Validate that value is strictly a bool."""
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean, got {type(value).__name__}")
    return value


def require_str(value: Any, name: str) -> str:
    """Validate that value is a string."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {type(value).__name__}")
    return value


def require_non_empty_str(value: Any, name: str) -> str:
    """Validate that value is a non-empty, non-whitespace string and strip padding."""
    text = require_str(value, name).strip()
    if not text:
        raise ValueError(f"{name} must be a non-empty string")
    return text


def require_mapping(value: Any, name: str) -> dict[str, Any]:
    """Validate that value is a mapping with string keys and return a fresh dict."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping, got {type(value).__name__}")
    copied: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError(f"{name} keys must be strings, got {type(key).__name__}")
        copied[key] = item
    return copied


def materialize_sequence(
    items: Any,
    name: str,
    *,
    allow_empty: bool = False,
) -> list[Any]:
    """Materialize a non-string, non-mapping iterable into a fresh list."""
    if items is None or isinstance(items, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{name} must be a sequence or iterable of items, got {type(items).__name__}")
    if not isinstance(items, Iterable):
        raise ValueError(f"{name} must be iterable, got {type(items).__name__}")
    materialized = list(items)
    if not allow_empty and not materialized:
        raise ValueError(f"{name} must not be empty")
    return materialized
