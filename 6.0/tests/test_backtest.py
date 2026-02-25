"""Tests for backtest utilities."""

import pandas as pd
import numpy as np

from backtest import portfolio_pnl_from_prices, backtest_var


def test_portfolio_pnl_from_prices():
    prices = pd.DataFrame(
        {"A": [100, 101, 99], "B": [50, 52, 53]},
        index=pd.date_range("2024-01-01", periods=3),
    )
    pnl = portfolio_pnl_from_prices(prices, {"A": 10, "B": 5})
    # Day 2: A +1*10, B +2*5 = 10 + 10 = 20
    # Day 3: A -2*10, B +1*5 = -20 + 5 = -15
    assert np.allclose(pnl.values, [20.0, -15.0])


def test_backtest_var_counts_exceedances():
    prices = pd.DataFrame(
        {"A": [100, 90, 95, 80]},
        index=pd.date_range("2024-01-01", periods=4),
    )
    result = backtest_var({"A": 1}, var_threshold=7.0, start="2024-01-01", end="2024-01-05", prices=prices)
    # PnL series: -10, +5, -15 -> losses: 10, -5, 15 -> exceedances > 7 are 2
    assert result["exceedances"] == 2
