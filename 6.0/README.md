# Risk Calculator v6.0

Portfolio risk-neutral P&L distribution modeling from options data. The pipeline:
1. Fetch options data and spot prices from Yahoo Finance.
2. Build an implied-volatility surface.
3. Extract risk-neutral PDFs via Breeden-Litzenberger.
4. Combine into a portfolio PDF (convolution or Gaussian copula).

## Requirements
- Python 3.11+
- `conda` environment `risk-calculator` recommended

Install dependencies:
```bash
pip install -r 6.0/requirements.txt
```

## Quick Start
Run tests:
```bash
conda run -n risk-calculator pytest -q 6.0/tests
```

Run a single analysis from Python:
```python
from portfolio import analyze_portfolio

results = analyze_portfolio(
    positions={"AAPL": 100, "AMZN": 50},
    r=0.05,
    target_tte=30,
)
```

Use a yield curve and physical-measure adjustment:
```python
results = analyze_portfolio(
    positions={"AAPL": 100},
    r=0.03,
    yield_curve=[(30, 0.03), (90, 0.035), (365, 0.04)],
    target_tte=60,
    use_physical_measure=True,
    equity_risk_premium=0.04,
)
```

## UI
Dash UI entrypoint:
```bash
conda run -n risk-calculator python 6.0/ui/app.py
```

## Data Caching
Market data is cached under `6.0/data` with a TTL (`cache_ttl_minutes` in `config.py`).
Force refresh by passing `force_fetch=True` to `analyze_portfolio`.
IV surfaces are cached under `6.0/data/iv_cache` with a TTL (`iv_cache_ttl_minutes`).

## Rates and Dividends
- Yield curve support: pass `yield_curve` as `(tte_days, rate)` pairs; rates are linearly interpolated.
- Dividend yield sourcing: `analyze_portfolio` pulls trailing dividend yield from Yahoo Finance by default. Override with `dividend_yields={"AAPL": 0.015}`.

## Scenario and Backtesting
Scenario analysis reuses a single base fetch/surface and applies spot/vol/rate shocks:
```python
from scenarios import Scenario
from portfolio import analyze_scenarios

scenarios = [
    Scenario(name="down10", spot_shock_pct=-0.10, vol_shift=0.03, rate_shift=0.01),
]
results = analyze_scenarios(
    positions={"AAPL": 100},
    r=0.04,
    target_tte=30,
    scenarios=scenarios,
)
```

Fixed-threshold VaR backtest:
```python
from backtest import backtest_var

bt = backtest_var(
    positions={"AAPL": 100},
    var_threshold=500.0,
    start="2023-01-01",
    end="2024-01-01",
)
```

## Key Modules
- `portfolio.py`: Orchestrates the end-to-end pipeline.
- `stock_data_utils.py`: Yahoo Finance fetch, cache, and cleaning.
- `iv_surface.py`: IV surface construction and smoothing.
- `pdf.py`: PDF extraction and portfolio combination.
- `option_calculations.py`: Pricing, deltas, and IV solver.

## Known Limitations
- Physical measure is an exponential tilt of the risk-neutral PDF (approximation).
- Dividend yield is sourced from Yahoo Finance and may be stale or missing.
- Data quality depends on Yahoo Finance availability and liquidity.

## Roadmap (Short)
- Yield curve support for `r`.
- Dividend yield sourcing.
- Physical-measure adjustments.
- Scenario/stress testing.
- Backtesting of VaR exceedances.
