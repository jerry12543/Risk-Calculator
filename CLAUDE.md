# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Portfolio risk-neutral probability density function (PDF) calculator. Extracts risk-neutral distributions from real-time Yahoo Finance options data using binomial tree pricing, implied volatility calibration, and the Breeden-Litzenberger formula.

The project is organized into versioned directories (1.0 through 6.0). **Version 6.0 is the active/current version** — all new development happens there.

## Commands

```bash
# Run all tests
pytest 6.0/tests/ -v

# Run a single test file
pytest 6.0/tests/test_option_calculations.py -v

# Run a specific test
pytest 6.0/tests/test_option_calculations.py::TestBinomialModel::test_european_call -v

# Install dependencies
pip install -r 6.0/requirements.txt
```

There is no Makefile, pyproject.toml, linter, or CI/CD pipeline configured.

## Architecture

### Core Pipeline (v6)

```
portfolio.py  (orchestrator — analyze_portfolio())
├── stock_data_utils.py   — Yahoo Finance fetching, Parquet caching, data cleaning
├── option_calculations.py — Binomial tree pricing (CRR/JR/EQP/TRG), IV solver, delta
├── iv_surface.py          — IV surface construction, outlier removal, Savitzky-Golay smoothing
└── pdf.py                 — Breeden-Litzenberger PDF extraction, convolution, risk statistics
```

**Data flow:** Fetch options chain → compute IV & delta (parallel via joblib) → build IV surface → interpolate call prices on uniform strike grid → extract PDF via second derivative → convolve individual stock PDFs for portfolio-level distribution.

### Key Design Details

- **Two analysis modes**: single TTE (point-in-time) and TTE surface (across expirations)
- **Parquet caching**: atomic writes (temp file → rename), ZSTD compression, metadata stores `last_price`, `schema_version` (v1.1)
- **IV solver**: Newton-Raphson on Black-Scholes closed-form with Brenner-Subrahmanyam initial guess, fallback to bisection on binomial tree
- **Parallelization**: `joblib.Parallel(n_jobs=-1)` for IV/delta computation, `ThreadPoolExecutor(max_workers=10)` for options chain fetching
- **Correlation**: optional Gaussian copula for multi-stock portfolio convolution

### Version History

| Version | Focus |
|---------|-------|
| 1.0 | Proof of concept (web scraping, C++ Bezier splines) |
| 2.0 | Binomial pricing, yfinance, HDF5 storage |
| 3.0 | Risk-neutral PDFs, tenacity retries, type hints |
| 4.0 | Parquet migration, atomic writes |
| 5.0 | Portfolio features, IV surface module, PDF module |
| **6.0** | **Test suite, Newton-Raphson IV solver, security fixes** |

## Testing

Tests live in `6.0/tests/`. The test suite uses:
- `conftest.py` with Black-Scholes reference implementations as fixtures
- Parametrized tests across binomial methods and strike ranges
- Property-based validation (PDFs integrate to ~1.0, non-negative)
- Mock data (synthetic options DataFrames) for deterministic testing

## Environment

- **Python 3.11** (virtualenv at `~/virtualenvs/RiskCalcPyEnv`)
- **Jupyter kernel**: `RiskCalcPyEnv`
- Core deps: numpy, scipy, pandas, yfinance, pyarrow, joblib, tenacity, matplotlib
- Test deps: pytest, pytest-mock

## Naming Conventions

The codebase mixes camelCase and snake_case (legacy). Key class/function names to know:
- `binomial_model` — pricing engine class
- `findIV` — IV solver class
- `fillDFIVDelta()` — parallel IV/delta computation on a DataFrame
- `DeltaToStrike()` — binary search from delta to strike
- `analyze_portfolio()` — main entry point
