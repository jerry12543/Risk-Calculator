# Risk Calculator

A Python toolkit for options pricing, implied volatility calculation, and risk-neutral probability density estimation using binomial tree models and Yahoo Finance data.

## Core Pipeline

Given an input stock ticker, the end-to-end workflow (defined in `4.0/flow.ipynb`) is:

1. **Fetch data** — scrape stock price and full options chains from Yahoo Finance via `yfinance`
2. **Price options** — use binomial tree models to compute theoretical option values
3. **Calibrate IV** — solve for implied volatility by binary-searching over sigma until the model price matches the market mid-price
4. **Compute Greeks** — calculate Delta for each option (BSM formula for European, finite-difference on the tree for American)
5. **Build volatility surfaces** — delta vs IV and strike vs IV across expirations
6. **Estimate risk-neutral PDF** — apply the Breeden-Litzenberger formula (second derivative of call prices w.r.t. strike)
7. **Portfolio PDF** — combine individual stock PDFs into a portfolio-level distribution

## Project Structure

```
Risk_Calculator/
├── 1.0/                    # v1 — proof of concept
│   ├── securities.py       # Stock class: scrapes price/quote via BeautifulSoup
│   ├── get_data.py         # HTML scraping helpers for Yahoo Finance
│   ├── YF_HTML_ELEMENTS.py # CSS class selectors for YF page elements
│   ├── draggable_plot.py   # Interactive matplotlib plot with drag/add/remove points
│   ├── calculate_splines.cpp  # C++ Bezier spline engine (pybind11)
│   ├── CMakeLists.txt      # CMake build for the C++ extension
│   ├── models.py           # Trapezoidal numerical integration
│   └── *.ipynb             # Exploratory notebooks
│
├── 2.0/                    # v2 — binomial pricing models
│   ├── option_calculations.py  # binomial_model, findIV, fillDFIVDelta
│   ├── stock_data_utils.py     # yfinance fetcher, HDF5 read/write
│   └── *.ipynb                 # Theory notebooks (archived in archive/)
│
├── 3.0/                    # v3 — risk-neutral densities
│   ├── option_calculations.py  # adds DeltaToStrike(), type hints, docstrings
│   ├── stock_data_utils.py     # adds logging, tenacity retries, ThreadPoolExecutor
│   ├── Breeden-Litzenberger-formula-for-risk-neutral-densities.ipynb
│   └── archive/
│
├── 4.0/                    # v4 — production infrastructure
│   ├── stock_data_utils.py # Parquet storage, atomic writes, schema versioning
│   ├── flow.ipynb          # End-to-end workflow notebook
│   └── data/               # Parquet files (e.g. AMZN.parquet)
│
├── 5.0/                    # v5 — skipped/placeholder
│
└── 6.0/                    # v6 — production-grade analytical terminal, interactive UI (current)
    ├── ui/                 # Dash interactive dashboard components
    ├── data/               # Cached options chains and stock metadata
    ├── tests/              # Pytest battery for risk math and pipeline
    ├── pdf.py              # Breeden-Litzenberger probability & Copula estimation
    ├── portfolio.py        # Core orchestrator and risk integration
    ├── option_calculations.py # Vectorized O(N) Binomial Trees
    └── iv_surface.py       # Implied volatility surface generator
```

## Key Modules

### `option_calculations.py` (v2+)

- **`binomial_model`** — prices American and European calls/puts using four binomial tree methods:
  - **CRR** (Cox-Ross-Rubinstein): `u = exp(sigma * sqrt(dt))`, `d = 1/u`
  - **JR** (Jarrow-Rudd): drift-adjusted with `pu = 0.5`
  - **EQP** (Equal Probability): log-price tree, `pu = 0.5`
  - **TRG** (Trigeorgis): log-price tree, symmetric `dxu`/`dxd`
  - Trees stored as flattened 1D arrays of size `N*(N+1)/2`
  - American exercise: backward induction with early-exercise check at each node
  - European exercise: simplified backward pass (no full tree stored)
- **`binomial_model.calc_delta()`** — BSM delta for European; finite-difference `(V_up - V_down)/(S_up - S_down)` for American
- **`binomial_model.DeltaToStrike()`** (v3+) — binary search to find the strike price corresponding to a target delta
- **`findIV`** — binary search over sigma in `[min, max]` at a given decimal precision; uses TRG method internally
- **`FromRow` / `fillDFIVDelta()`** — applies IV + Delta computation to an entire options DataFrame in parallel via `joblib.Parallel`
- Hardcoded risk-free rate: `r = 0.0543`; tree steps default: `N = 100`

### `stock_data_utils.py`

**v2:** Simple `yfinance` wrapper. Stores data in HDF5 (`{symbol}_needed_data.h5`) with keys `options_data` and `last_price`. Fetches locally first, falls back to scraping.

**v3:** Adds `logging` (DEBUG level), `tenacity` retry decorator on `safe_fetch_option_chain()` (3 attempts, exponential backoff), `ThreadPoolExecutor` (10 workers) for parallel expiration date fetching, and `clean_options_data()` that computes mid-price and TTE.

**v4:** Replaces HDF5 with **Apache Parquet** via PyArrow:
- `save_data()` — atomic write: writes to `.tmp_{symbol}.parquet`, then renames
- Parquet metadata stores `last_price`, `symbol`, `saved_at`, `schema_version` (v1.1)
- ZSTD compression; category dtypes for the `type` column
- `_fetch_with_fallback()` — tries local Parquet first, scrapes on miss, up to 3 retries
- `_retrieve_local_data()` — reads price from Parquet metadata (avoids loading full DataFrame)

### Data flow through `stock_data_utils`

```
fetch_stock_price(symbol)          fetch_options_data(symbol)
        │                                    │
        ▼                                    ▼
 _fetch_with_fallback()             _fetch_with_fallback()
        │                                    │
        ├── _retrieve_local_data()           ├── _retrieve_local_data()
        │   (reads Parquet metadata)         │   (reads full Parquet)
        │                                    │
        └── scrape_stock_data()  ◄───────────┘
                │
                ├── ticker.fast_info['last_price']
                ├── ticker.options → expiration dates
                ├── ThreadPoolExecutor → safe_fetch_option_chain() per date
                ├── process_option_chain_data() → concat calls/puts + expiration
                └── save_data() → atomic Parquet write
```

### `clean_options_data()` output columns

| Column | Description |
|--------|-------------|
| `strike` | Option strike price |
| `mid` | Mid-price: `(bid + ask) / 2` |
| `type` | `"Call"` or `"Put"` (categorical) |
| `TTE (days)` | Days to expiration from today |
| `expiration` | Expiration date (datetime) |

## Environment

- **Python:** 3.11 (virtualenv at `~/virtualenvs/RiskCalcPyEnv`)
- **Kernel:** `RiskCalcPyEnv` (Jupyter)

## Dependencies

Core:
- `numpy`, `scipy`, `pandas` — numerical computation and data handling
- `yfinance` — Yahoo Finance API wrapper
- `joblib` — parallel IV/Delta computation
- `matplotlib` — plotting

v3+:
- `tenacity` — retry with exponential backoff
- `requests` — HTTP (used by tenacity retry condition)

v4+:
- `pyarrow` — Parquet read/write with metadata and ZSTD compression

v1 only:
- `beautifulsoup4`, `selenium` — HTML scraping (replaced by `yfinance` in v2)
- `pybind11` — C++/Python bindings for Bezier splines

## Version History

### 1.0 — Proof of Concept
- Web scraping from Yahoo Finance using BeautifulSoup + Selenium
- `Stock` class wrapping price, name, and quote table lookups via CSS selectors
- Interactive draggable matplotlib plot (left-click add/drag, right-click remove)
- C++ Bezier spline engine: cubic and quadratic Bezier curves, composited into a B-spline via `BezierSpline()`, exposed to Python via pybind11
- Trapezoidal numerical integration in `models.py`

### 2.0 — Binomial Pricing Models
- Four binomial tree methods (CRR, JR, EQP, TRG) in `binomial_model`
- Implied volatility solver via binary search (`findIV`)
- Delta calculation for American (finite-difference) and European (BSM) options
- Switched data source to `yfinance` library
- HDF5 local storage (`{symbol}_needed_data.h5`)
- Parallel IV/Delta fills via `joblib.Parallel(n_jobs=-1)`

### 3.0 — Risk-Neutral Densities
- Breeden-Litzenberger formula for extracting risk-neutral PDFs from option prices
- `DeltaToStrike()` binary search method on `binomial_model`
- Comprehensive DEBUG-level logging throughout `stock_data_utils`
- `tenacity` retry decorator on option chain fetches (3 attempts, exponential backoff 2-10s)
- `ThreadPoolExecutor` (10 workers) for concurrent expiration date fetching
- Type hints and docstrings added to `option_calculations.py`

### 4.0 — Production Infrastructure
- Migrated storage from HDF5 to Apache Parquet (PyArrow) with ZSTD compression
- Atomic writes via temp file + POSIX rename
- Parquet metadata: `last_price`, `symbol`, `saved_at`, `schema_version` (v1.1)
- `_retrieve_local_data()` reads price from metadata without loading the full DataFrame
- End-to-end workflow defined in `flow.ipynb`

### 5.0 — Placeholder
- Skipped version placeholder.

### 6.0 — Production-Ready Terminal
- Interactive quantitative dashboard via Dash and Plotly (Dark theme Medallion Terminal)
- Vectorized O(N) Binomial Trees for real-time pricing and IV calibration
- Fast discrete KDE copula approach for portfolio PDF convolution
- Centralized `RiskConfig` configuration management across all modules
- 3D Volatility surface extraction and visualization
- Enhanced data quality algorithms (filtering illiquid options, stale cache staleness detection)
- Established Python packaging (`pyproject.toml`) and CI/CD GitHub Actions pipeline
