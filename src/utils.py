"""
utils.py — Shared utility functions for the ranking pipeline.

Contains:
  - clamp(): Clamp a value to [lo, hi]
  - normalize_0_1(): Min-max normalization of a list
  - safe_divide(): Division with zero denominator guard
  - count_keyword_matches(): Count unique keyword hits in text
  - ensure_dir(): Create directory if not exists
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """
    Clamp a value to [lo, hi].

    Args:
        value: Input value.
        lo:    Lower bound (default 0.0).
        hi:    Upper bound (default 1.0).

    Returns:
        Clamped float.
    """
    return max(lo, min(hi, value))


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Divide numerator by denominator, returning default if denominator is zero.

    Args:
        numerator:   The numerator.
        denominator: The denominator.
        default:     Value to return when denominator == 0.

    Returns:
        float result.
    """
    if denominator == 0:
        return default
    return numerator / denominator


def count_keyword_matches(text: str, keywords: List[str]) -> int:
    """
    Count the number of unique keywords from the list that appear in text.
    Text should already be lowercased for performance.

    Args:
        text:     Target text (lowercased).
        keywords: List of keyword strings (lowercased).

    Returns:
        Count of unique keywords present in text.
    """
    return sum(1 for kw in keywords if kw in text)


def has_any_keyword(text: str, keywords: List[str]) -> bool:
    """
    Return True if any keyword in the list is found in text.

    Args:
        text:     Target text (lowercased).
        keywords: List of keyword strings (lowercased).

    Returns:
        bool.
    """
    return any(kw in text for kw in keywords)


def normalize_0_1(values: List[float]) -> List[float]:
    """
    Min-max normalize a list of floats to [0, 1].
    If all values are equal, returns a list of 0.5.

    Args:
        values: List of numeric values.

    Returns:
        Normalized list of same length.
    """
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    span = hi - lo
    if span == 0:
        return [0.5] * len(values)
    return [(v - lo) / span for v in values]


def ensure_dir(path: Path) -> Path:
    """
    Create directory (and parents) if it does not exist.

    Args:
        path: Directory path to create.

    Returns:
        The same Path, for chaining.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def format_lpa(lpa: float) -> str:
    """
    Format an INR LPA value as a readable string.

    Args:
        lpa: Lakhs per annum value.

    Returns:
        e.g. "25.0L" or "1.2Cr"
    """
    if lpa >= 100:
        return f"{lpa / 100:.1f}Cr"
    return f"{lpa:.1f}L"
