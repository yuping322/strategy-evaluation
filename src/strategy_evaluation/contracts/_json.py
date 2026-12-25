"""Strict RFC 8259 JSON parsing helper rejecting NaN/Infinity constants."""

from __future__ import annotations

import json
from typing import Any


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token}")


def loads_strict_json(text: str) -> Any:
    """Parse JSON while rejecting NaN, Infinity, and -Infinity constants."""
    return json.loads(text, parse_constant=_reject_non_finite_constant)
