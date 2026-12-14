"""
helpers.py - Small utility functions used in the 
UNet, GaussianDiffusion, and Trainer classes.
"""

from __future__ import annotations

from typing import List, Tuple


# ──────────────────────────────────────────────────────────────────────────────
# General-purpose helpers
# ──────────────────────────────────────────────────────────────────────────────


def exists(value) -> bool:
    """Return ``True`` iff *value* is **not** ``None``."""
    return value is not None


def default(value, fallback):
    """
    If *value* is ``None`` return *fallback*.

    *fallback* may be a value **or** a 0-ary callable to be invoked lazily.
    """
    if exists(value):
        return value
    return fallback() if callable(fallback) else fallback


def cast_tuple(item, length: int = 1) -> Tuple:
    """Broadcast *item* to a tuple of length *length* (no copy if already tuple)."""
    return item if isinstance(item, tuple) else (item,) * length


def divisible_by(numerator: int, denominator: int) -> bool:
    """``True`` iff *numerator* is an integer multiple of *denominator*."""
    return numerator % denominator == 0


def split_into_groups(total: int, group_size: int) -> List[int]:
    """
    Break *total* samples into a list of subgroup sizes.

    Example
    -------
    >>> split_into_groups(10, 4)  # → [4, 4, 2]
    """
    full_groups, remainder = divmod(total, group_size)
    sizes = [group_size] * full_groups
    if remainder:
        sizes.append(remainder)
    return sizes
