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

## UI
Dash UI entrypoint:
```bash
conda run -n risk-calculator python 6.0/ui/app.py
```

## Data Caching
Market data is cached under `6.0/data` with a TTL (`cache_ttl_minutes` in `config.py`).
Force refresh by passing `force_fetch=True` to `analyze_portfolio`.

## Key Modules
- `portfolio.py`: Orchestrates the end-to-end pipeline.
- `stock_data_utils.py`: Yahoo Finance fetch, cache, and cleaning.
- `iv_surface.py`: IV surface construction and smoothing.
- `pdf.py`: PDF extraction and portfolio combination.
- `option_calculations.py`: Pricing, deltas, and IV solver.

## Known Limitations
- Risk-neutral PDFs only (no physical-measure adjustment).
- Dividend yield defaults to zero (not sourced automatically).
- Single flat risk-free rate (`r`) across maturities.
- Data quality depends on Yahoo Finance availability and liquidity.

## Roadmap (Short)
- Yield curve support for `r`.
- Dividend yield sourcing.
- Physical-measure adjustments.
- Scenario/stress testing.
