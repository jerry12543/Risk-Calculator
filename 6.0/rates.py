"""Yield curve utilities."""

from __future__ import annotations

from typing import Iterable

import numpy as np


def _normalize_curve(
    yield_curve: dict[float, float] | Iterable[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(yield_curve, dict):
        items = list(yield_curve.items())
    else:
        items = list(yield_curve)
    if not items:
        raise ValueError("yield_curve must contain at least one (tte_days, rate) pair")
    items = sorted(items, key=lambda x: x[0])
    tenors = np.array([float(t) for t, _ in items], dtype=float)
    rates = np.array([float(r) for _, r in items], dtype=float)
    if np.any(tenors <= 0):
        raise ValueError("yield_curve tenors must be positive (days)")
    return tenors, rates


def rate_for_tte(
    tte_days: float,
    r: float,
    yield_curve: dict[float, float] | Iterable[tuple[float, float]] | None = None,
) -> float:
    """Return the annualized rate for a given TTE (in days).

    If yield_curve is provided, linearly interpolate and flat-extrapolate
    at the boundaries. Otherwise return r.
    """
    if yield_curve is None:
        return float(r)
    tenors, rates = _normalize_curve(yield_curve)
    t = float(tte_days)
    if t <= tenors[0]:
        return float(rates[0])
    if t >= tenors[-1]:
        return float(rates[-1])
    return float(np.interp(t, tenors, rates))
