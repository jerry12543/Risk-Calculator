"""Backtesting utilities for portfolio VaR."""

from __future__ import annotations

from typing import Iterable

import pandas as pd
import numpy as np
import yfinance as yf


def fetch_price_history(
    symbols: Iterable[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """Fetch adjusted close prices for symbols over a date range."""
    data = yf.download(list(symbols), start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"].copy()
    else:
        prices = data[["Close"]].copy()
        prices.columns = list(symbols)
    return prices.dropna(how="all")


def portfolio_pnl_from_prices(
    prices: pd.DataFrame,
    positions: dict[str, int],
) -> pd.Series:
    """Compute daily P&L series from price history and positions."""
    aligned = prices[list(positions.keys())].dropna()
    deltas = aligned.diff().dropna()
    pnl = sum(deltas[sym] * positions[sym] for sym in positions)
    return pnl


def backtest_var(
    positions: dict[str, int],
    var_threshold: float,
    start: str,
    end: str,
    prices: pd.DataFrame | None = None,
) -> dict:
    """Backtest a fixed VaR threshold against historical P&L."""
    if prices is None:
        prices = fetch_price_history(positions.keys(), start=start, end=end)

    pnl = portfolio_pnl_from_prices(prices, positions)
    losses = -pnl
    exceed = losses > var_threshold
    total = int(exceed.count())
    hits = int(exceed.sum())
    hit_rate = hits / total if total > 0 else 0.0

    return {
        "total_days": total,
        "exceedances": hits,
        "exceedance_rate": hit_rate,
        "var_threshold": float(var_threshold),
    }
