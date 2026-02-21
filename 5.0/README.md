# v5.0 — Portfolio Risk-Neutral PDF Calculator

Self-contained pipeline that takes a portfolio of stock positions and produces a portfolio-level probability density function using real market options data.

## Usage

```python
import portfolio

results = portfolio.analyze_portfolio(
    positions={"AAPL": 100, "AMZN": 50},
    r=0.0425,           # risk-free rate
    target_tte=30,       # 30-day horizon
    force_fetch=True,    # re-scrape from Yahoo Finance
)

# results["individual_pdfs"]  — {symbol: (returns, pdf)}
# results["portfolio_pdf"]    — (pnl_grid, pdf)
# results["statistics"]       — per-stock and portfolio stats (VaR, CVaR, etc.)
# results["prices"]           — {symbol: current_price}
```

See `flow.ipynb` for a full demo with plots.

## Pipeline

```
Yahoo Finance → clean options data → IV + Delta (binomial TRG)
    → IV surface (SavGol smoothing) → call prices on uniform strike grid
    → Breeden-Litzenberger PDF → return-space PDF → convolve → portfolio PDF
```

## Modules

| File | Purpose |
|------|---------|
| `portfolio.py` | Top-level orchestrator: `analyze_portfolio()` |
| `stock_data_utils.py` | Yahoo Finance fetching, Parquet caching (from v4) |
| `option_calculations.py` | Binomial tree pricing, IV solver, Delta (from v3, `r` parameterized) |
| `iv_surface.py` | 2-step IV surface: SavGol smoothing + interpolation (from v3 notebook) |
| `pdf.py` | Breeden-Litzenberger extraction, return-space conversion, portfolio convolution, statistics |
| `flow.ipynb` | Demo notebook |

## Assumptions and Limitations

- **Independence**: Stock return PDFs are combined via convolution, assuming independence. This underestimates tail risk for correlated assets.
- **Risk-neutral**: PDFs are risk-neutral (extracted from option prices), not physical. They reflect market-implied probabilities, not historical ones.
- **Single expiration**: PDF is extracted at a single target TTE (default 30 days). The IV surface interpolates across available expirations.
- **European pricing for PDF**: Even though the IV calibration uses American options (binomial tree), the final call prices for Breeden-Litzenberger are priced as European to avoid early-exercise distortion in the second derivative.

## Changes from Previous Versions

- `r` (risk-free rate) is now a parameter everywhere — no longer hardcoded as 0.0543
- Fixed `pd.dataFrame` typo (v3 bug)
- Fixed `fetch_stock_price` return value handling (v3 bug)
- Consistent byte-key encoding for Parquet metadata
- IV surface construction extracted from notebook into reusable `iv_surface.py`
- Breeden-Litzenberger extracted from notebook into `pdf.py` with normalization
