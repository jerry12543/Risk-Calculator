"""Shared test fixtures for v6 test suite."""

import numpy as np
trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))

import pandas as pd
import pytest
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Black-Scholes analytical reference implementations
# ---------------------------------------------------------------------------

def bs_call_price(S0, K, T, r, sigma, q=0.0):
    """European call price (Black-Scholes closed form)."""
    if T <= 0 or sigma <= 0:
        return max(S0 * np.exp(-q * max(T, 0)) - K * np.exp(-r * max(T, 0)), 0.0)
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_put_price(S0, K, T, r, sigma, q=0.0):
    """European put price (Black-Scholes closed form)."""
    if T <= 0 or sigma <= 0:
        return max(K * np.exp(-r * max(T, 0)) - S0 * np.exp(-q * max(T, 0)), 0.0)
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * np.exp(-q * T) * norm.cdf(-d1)


def bs_delta(S0, K, T, r, sigma, q=0.0, option_type="call"):
    """BSM delta for European options."""
    if T <= 0 or sigma <= 0:
        if option_type == "call":
            return 1.0 if S0 > K else 0.0
        else:
            return -1.0 if S0 < K else 0.0
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    if option_type == "call":
        return np.exp(-q * T) * norm.cdf(d1)
    return np.exp(-q * T) * (norm.cdf(d1) - 1.0)


def bs_vega(S0, K, T, r, sigma, q=0.0):
    """BSM vega (sensitivity of price to volatility)."""
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return S0 * np.exp(-q * T) * np.sqrt(T) * norm.pdf(d1)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def standard_params():
    """Canonical option parameters for testing."""
    return dict(S0=100.0, K=100.0, T=0.25, r=0.05, q=0.0, sigma=0.20, N=200)


@pytest.fixture
def sample_options_df():
    """Synthetic cleaned options DataFrame (matches clean_options_data output)."""
    today = pd.Timestamp.today().normalize()
    exp_30 = today + pd.Timedelta(days=30)
    exp_60 = today + pd.Timedelta(days=60)

    data = {
        "strike": [90, 95, 100, 105, 110, 90, 95, 100, 105, 110],
        "mid": [12.5, 8.2, 5.0, 2.8, 1.2, 0.8, 1.5, 3.0, 5.5, 9.0],
        "type": pd.Categorical(
            ["Call"] * 5 + ["Put"] * 5, categories=["Call", "Put"]
        ),
        "TTE (days)": [30, 30, 30, 30, 30, 60, 60, 60, 60, 60],
        "expiration": [exp_30] * 5 + [exp_60] * 5,
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_raw_options_df():
    """Synthetic raw options DataFrame (before clean_options_data)."""
    today = pd.Timestamp.today().normalize()
    exp = (today + pd.Timedelta(days=30)).strftime("%Y-%m-%d")

    data = {
        "strike": [90.0, 95.0, 100.0, 105.0, 110.0],
        "bid": [11.0, 7.0, 4.0, 2.0, 0.5],
        "ask": [14.0, 9.4, 6.0, 3.6, 1.9],
        "type": pd.Categorical(["Call"] * 5, categories=["Call", "Put"]),
        "expiration": [exp] * 5,
        "volume": [100, 200, 500, 300, 50],
    }
    return pd.DataFrame(data)


@pytest.fixture
def normal_pdf():
    """Standard normal PDF on [-5, 5] with 10001 points."""
    x = np.linspace(-5, 5, 10001)
    pdf = norm.pdf(x)
    # Normalize to integrate to 1 on this grid
    integral = trapz(pdf, x)
    pdf = pdf / integral
    return x, pdf
