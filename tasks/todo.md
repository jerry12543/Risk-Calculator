# Plan
- [x] Add timing logs for surface generation and parallelize per-TTE slices.
- [x] Re-run tests in `risk-calculator` conda environment.
- [x] Avoid recomputation on tab switches by caching last analysis in UI.
- [x] Add timing panels in UI and enrich timing data from analysis pipeline.
- [x] Add fast surface mode (linear IV interpolation) for surface generation.
- [x] Fix empty options handling and add test.

# Review
- [x] Timing + parallel surface generation shipped; tests pass.
- [x] UI no longer recomputes on tab switch.

## v6.0 Frontend Blank Screen Fix
- [x] Reproduce the blank frontend behavior in `6.0/ui/app.py` and capture backend errors.
- [x] Identify the root cause in `6.0` backend/UI integration and implement a minimal fix.
- [x] Validate by running targeted tests and a direct callback/backend smoke check.
- [x] Document findings and verification results in the review section.

## Review (v6.0 Frontend Blank Screen Fix)
- [x] Root cause reproduced: `render_timing_panel` crashed on nested timing payloads with `TypeError: unsupported format string passed to dict.__format__`.
- [x] Fixed in `6.0/ui/components/sidebar.py` by flattening nested timing dicts and formatting values defensively.
- [x] Added regression test `6.0/tests/test_ui_sidebar.py`.
- [x] Verification:
  - `conda run -n risk-calculator pytest -q 6.0/tests/test_ui_sidebar.py` (pass)
  - `conda run -n risk-calculator pytest -q 6.0/tests/test_portfolio.py` (pass)
  - `conda run -n risk-calculator python -c "...render_timing_panel({...})..."` (pass)
  - `conda run -n risk-calculator python -c "...update_dashboard(...mocked nested timing...)..."` (pass)

## v6.0 Frontend Blank Screen Fix (Follow-up)
- [x] Reproduce runtime backend failure from default portfolio path.
- [x] Patch backend data cleaning so strict liquidity filters do not starve IV surface build.
- [x] Make correlation estimation resilient to yfinance/network failures.
- [x] Ensure dashboard shows visible error panel in main content when backend analysis fails.
- [x] Add/extend regression tests for fallback behavior and callback error rendering.
- [x] Verify with targeted tests and a real `analyze_portfolio` + `update_dashboard` smoke run.

## Review (v6.0 Frontend Blank Screen Fix Follow-up)
- [x] Root cause reproduced in backend: strict liquidity filters reduced options rows to near-zero (e.g., MSFT `0/171`), causing `build_iv_surface` failure and blank main content.
- [x] `clean_options_data` now applies guarded fallback for large chains, relaxing volume/openInterest (then spread cap) when strict retention is too sparse.
- [x] `estimate_correlation_matrix` now handles history fetch exceptions and returns identity matrix when valid series are insufficient.
- [x] `update_dashboard` now renders a visible center-panel error card instead of returning an empty div on backend exceptions.
- [x] Tests added/updated:
  - `6.0/tests/test_stock_data_utils.py` (liquidity fallback + correlation fetch failure)
  - `6.0/tests/test_ui_app.py` (non-blank callback error content)
- [x] Verification:
  - `conda run -n risk-calculator pytest -q 6.0/tests/test_stock_data_utils.py` (22 passed)
  - `conda run -n risk-calculator pytest -q 6.0/tests/test_ui_sidebar.py 6.0/tests/test_ui_app.py 6.0/tests/test_portfolio.py` (7 passed)
  - `conda run -n risk-calculator python -c "...analyze_portfolio(default rows)..."` (returns portfolio outputs)
  - `conda run -n risk-calculator python -c "...update_dashboard(default rows)..."` (returns `Graph Div Div Figure`)
