"""Scenario utilities for spot/vol/rate shocks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Scenario:
    name: str
    spot_shock_pct: float = 0.0
    vol_shift: float = 0.0
    rate_shift: float = 0.0


def apply_scenario(
    prices: dict[str, float],
    iv_surfaces: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    scenario: Scenario,
) -> tuple[dict[str, float], dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Apply spot and vol shocks to prices and IV surfaces."""
    shocked_prices = {}
    shocked_surfaces = {}
    for sym, price in prices.items():
        shocked_prices[sym] = price * (1.0 + scenario.spot_shock_pct)

    for sym, (delta_grid, tte_grid, vol_surface) in iv_surfaces.items():
        v = np.maximum(vol_surface + scenario.vol_shift, 0.0)
        shocked_surfaces[sym] = (delta_grid, tte_grid, v)

    return shocked_prices, shocked_surfaces


def shift_yield_curve(
    yield_curve: Iterable[tuple[float, float]] | None,
    rate_shift: float,
) -> list[tuple[float, float]] | None:
    """Apply a parallel shift to a yield curve."""
    if yield_curve is None:
        return None
    return [(float(t), float(r) + rate_shift) for t, r in yield_curve]
