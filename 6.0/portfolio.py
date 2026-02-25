"""Top-level orchestrator for portfolio risk-neutral PDF analysis."""

import numpy as np
import time
trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))

import logging

import logging

import stock_data_utils
import iv_surface
import pdf
from config import RiskConfig, DEFAULT_CONFIG
from rates import rate_for_tte
from scenarios import Scenario, apply_scenario, shift_yield_curve
from iv_surface import compute_iv_cache_key

logger = logging.getLogger(__name__)


def analyze_portfolio(
    positions: dict[str, int],
    r: float,
    target_tte: float | None = None,
    tte_range: tuple[float, float] | None = None,
    n_tte_steps: int = 30,
    force_fetch: bool = False,
    use_copula: bool = True,
    correlation_period: str = "1y",
    yield_curve: dict[float, float] | list[tuple[float, float]] | None = None,
    dividend_yields: dict[str, float] | None = None,
    use_physical_measure: bool = False,
    equity_risk_premium: float = 0.0,
    prefetch_data: bool = True,
    cfg: RiskConfig | None = None,
) -> dict:
    """
    End-to-end portfolio PDF analysis.

    Can operate in two modes:
    - Single TTE: set target_tte (default 30 days). Returns one PDF per stock + portfolio.
    - TTE surface: set tte_range=(min_days, max_days). Returns a PDF surface across TTEs.

    Args:
        positions: {symbol: num_shares}, e.g. {"AAPL": 100, "AMZN": 50}.
        r: Risk-free rate (annualized), e.g. 0.05 for 5%.
        target_tte: Single TTE in days (used if tte_range is None).
        tte_range: (min_days, max_days) for surface mode, e.g. (7, 365).
        n_tte_steps: Number of TTE steps in surface mode.
        force_fetch: If True, re-scrape from Yahoo Finance.
        use_copula: If True and >1 stock, use Gaussian copula for correlation.
            If False, uses independence-assuming convolution.
        correlation_period: Historical lookback for correlation estimation
            (yfinance format, e.g. "1y", "6mo").
        yield_curve: Optional term structure of rates as (tte_days, rate) pairs.
        dividend_yields: Optional per-symbol dividend yields (annualized).
        use_physical_measure: If True, tilt PDFs to a physical-measure target mean.
        equity_risk_premium: Annualized premium added to (r - q) for physical measure.

    Returns:
        Dict with keys:
            prices: {symbol: float}
            iv_surfaces: {symbol: (delta_grid, tte_grid, vol_surface)}
            correlation_matrix: np.ndarray or None (if copula used)

        Single-TTE mode also includes:
            individual_pdfs: {symbol: (returns, pdf_returns)}
            portfolio_pdf: (pnl_grid, pdf_values)
            statistics: {symbol: stats_dict, "portfolio": stats_dict}

        Surface mode also includes:
            pdf_surface: {symbol: (tte_values, returns_grid, pdf_matrix)}
            portfolio_surface: (tte_values, pnl_grid, pdf_matrix)
    """
    if cfg is None:
        cfg = DEFAULT_CONFIG
    if not positions:
        raise ValueError("positions must be non-empty")
    for sym, qty in positions.items():
        if qty is None or int(qty) <= 0:
            raise ValueError(f"Position for {sym} must be positive (got {qty})")

    surface_mode = tte_range is not None
    if not surface_mode and target_tte is None:
        target_tte = 30.0

    symbols = list(positions.keys())
    prices = {}
    dividends = {}
    iv_surfaces = {}
    timing = {}
    t_start = time.perf_counter()

    # Step 1: Fetch data (optionally prefetch) and build IV surfaces (once per stock)
    if prefetch_data and len(symbols) > 1:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _fetch(sym: str):
            return (
                sym,
                stock_data_utils.fetch_stock_price(sym, force=force_fetch, cfg=cfg),
                stock_data_utils.fetch_options_data(sym, process=True, force=force_fetch, cfg=cfg),
            )

        fetch_results = {}
        with ThreadPoolExecutor(max_workers=min(len(symbols), cfg.max_fetch_workers)) as executor:
            futures = {executor.submit(_fetch, symbol): symbol for symbol in symbols}
            for future in as_completed(futures):
                sym = futures[future]
                try:
                    sym, S0, options_data = future.result()
                except Exception as e:
                    logger.error(f"[analyze_portfolio] Prefetch failed for {sym}: {e}")
                    raise
                fetch_results[sym] = (S0, options_data)
    else:
        fetch_results = {}
        for symbol in symbols:
            S0 = stock_data_utils.fetch_stock_price(symbol, force=force_fetch, cfg=cfg)
            options_data = stock_data_utils.fetch_options_data(symbol, process=True, force=force_fetch, cfg=cfg)
            fetch_results[symbol] = (S0, options_data)

    for symbol in symbols:
        logger.info(f"[analyze_portfolio] Fetching data for {symbol}...")
        t_fetch = time.perf_counter()
        S0, options_data = fetch_results[symbol]
        prices[symbol] = S0
        if dividend_yields and symbol in dividend_yields:
            q = float(dividend_yields[symbol])
        else:
            q = stock_data_utils.fetch_dividend_yield(symbol, price=S0, force=force_fetch, cfg=cfg)
        dividends[symbol] = q
        if cfg and cfg.enable_timing:
            timing.setdefault("per_symbol", {})[symbol] = {"fetch_s": time.perf_counter() - t_fetch}

        logger.info(f"[analyze_portfolio] Building IV surface for {symbol}...")
        t_iv = time.perf_counter()
        try:
            cache_key = compute_iv_cache_key(
                options_data, S0=S0, r=r, q=q, yield_curve=yield_curve, symbol=symbol, cfg=cfg
            )
        except Exception:
            cache_key = None
        delta_grid, tte_grid, vol_surface = iv_surface.build_iv_surface(
            options_data, S0=S0, r=r, q=q, yield_curve=yield_curve, cache_key=cache_key, cfg=cfg
        )
        iv_surfaces[symbol] = (delta_grid, tte_grid, vol_surface)
        if cfg and cfg.enable_timing:
            timing["per_symbol"][symbol]["iv_surface_s"] = time.perf_counter() - t_iv

    # Step 2: Estimate correlation matrix (if copula enabled and >1 stock)
    correlation_matrix = None
    if use_copula and len(symbols) > 1:
        logger.info(f"[analyze_portfolio] Estimating correlation matrix from {correlation_period} history...")
        correlation_matrix = stock_data_utils.estimate_correlation_matrix(
            symbols, period=correlation_period
        )

    result = {
        "prices": prices,
        "dividend_yields": dividends,
        "iv_surfaces": iv_surfaces,
        "correlation_matrix": correlation_matrix,
    }

    if surface_mode:
        surface_result = _build_surface(
            positions, prices, iv_surfaces, r, tte_range, n_tte_steps,
            correlation_matrix, dividends, yield_curve, use_physical_measure,
            equity_risk_premium, cfg
        )
        result.update(surface_result)
    else:
        single_result = _build_single(
            positions, prices, iv_surfaces, r, target_tte,
            correlation_matrix, dividends, yield_curve,
            use_physical_measure, equity_risk_premium, cfg
        )
        result.update(single_result)

    if cfg and cfg.enable_timing:
        timing["total_s"] = time.perf_counter() - t_start
        extra = result.get("timing", {})
        extra.update(timing)
        result["timing"] = extra
    return result


def prefetch_iv_surfaces(
    symbols: list[str],
    r: float,
    force_fetch: bool = False,
    yield_curve: dict[float, float] | list[tuple[float, float]] | None = None,
    dividend_yields: dict[str, float] | None = None,
    cfg: RiskConfig | None = None,
) -> dict[str, str | None]:
    """Prefetch IV surfaces for a list of symbols, populating the cache."""
    if cfg is None:
        cfg = DEFAULT_CONFIG
    if not symbols:
        return {}

    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _fetch(sym: str):
        return (
            sym,
            stock_data_utils.fetch_stock_price(sym, force=force_fetch, cfg=cfg),
            stock_data_utils.fetch_options_data(sym, process=True, force=force_fetch, cfg=cfg),
        )

    fetch_results = {}
    with ThreadPoolExecutor(max_workers=min(len(symbols), cfg.max_fetch_workers)) as executor:
        futures = {executor.submit(_fetch, symbol): symbol for symbol in symbols}
        for future in as_completed(futures):
            sym = futures[future]
            try:
                sym, S0, options_data = future.result()
            except Exception as e:
                logger.error(f"[prefetch_iv_surfaces] Fetch failed for {sym}: {e}")
                continue
            fetch_results[sym] = (S0, options_data)

    cache_keys = {}
    for symbol in symbols:
        if symbol not in fetch_results:
            cache_keys[symbol] = None
            continue
        S0, options_data = fetch_results[symbol]
        if dividend_yields and symbol in dividend_yields:
            q = float(dividend_yields[symbol])
        else:
            q = stock_data_utils.fetch_dividend_yield(symbol, price=S0, force=force_fetch, cfg=cfg)
        try:
            cache_key = compute_iv_cache_key(
                options_data, S0=S0, r=r, q=q, yield_curve=yield_curve, symbol=symbol, cfg=cfg
            )
        except Exception:
            cache_key = None
        iv_surface.build_iv_surface(
            options_data, S0=S0, r=r, q=q, yield_curve=yield_curve,
            cache_key=cache_key, cfg=cfg
        )
        cache_keys[symbol] = cache_key
    return cache_keys


def analyze_scenarios(
    positions: dict[str, int],
    r: float,
    scenarios: list[Scenario],
    target_tte: float | None = None,
    tte_range: tuple[float, float] | None = None,
    n_tte_steps: int = 30,
    force_fetch: bool = False,
    use_copula: bool = True,
    correlation_period: str = "1y",
    yield_curve: dict[float, float] | list[tuple[float, float]] | None = None,
    dividend_yields: dict[str, float] | None = None,
    use_physical_measure: bool = False,
    equity_risk_premium: float = 0.0,
    cfg: RiskConfig | None = None,
) -> dict[str, dict]:
    """Run scenario analysis off a single base fetch/surface build."""
    base = analyze_portfolio(
        positions=positions,
        r=r,
        target_tte=target_tte,
        tte_range=tte_range,
        n_tte_steps=n_tte_steps,
        force_fetch=force_fetch,
        use_copula=use_copula,
        correlation_period=correlation_period,
        yield_curve=yield_curve,
        dividend_yields=dividend_yields,
        use_physical_measure=use_physical_measure,
        equity_risk_premium=equity_risk_premium,
        cfg=cfg,
    )

    results = {"base": base}
    prices = base["prices"]
    iv_surfaces = base["iv_surfaces"]
    dividends = base.get("dividend_yields", {})
    corr = base.get("correlation_matrix", None)

    for scn in scenarios:
        scn_prices, scn_surfaces = apply_scenario(prices, iv_surfaces, scn)
        scn_curve = shift_yield_curve(yield_curve, scn.rate_shift)
        if tte_range is None:
            res = _build_single(
                positions, scn_prices, scn_surfaces, r + scn.rate_shift,
                target_tte, corr, dividends, scn_curve,
                use_physical_measure, equity_risk_premium, cfg
            )
        else:
            res = _build_surface(
                positions, scn_prices, scn_surfaces, r + scn.rate_shift,
                tte_range, n_tte_steps, corr, dividends, scn_curve,
                use_physical_measure, equity_risk_premium, cfg
            )
        results[scn.name] = {
            **res,
            "prices": scn_prices,
            "iv_surfaces": scn_surfaces,
            "correlation_matrix": corr,
            "dividend_yields": dividends,
        }
    return results


def _build_single(positions, prices, iv_surfaces, r, target_tte,
                  correlation_matrix=None, dividend_yields=None,
                  yield_curve=None, use_physical_measure=False,
                  equity_risk_premium=0.0, cfg=None):
    """Extract PDFs at a single TTE."""
    symbols = list(positions.keys())
    stock_pdfs = {}
    stats = {}
    timing = {}

    for symbol in symbols:
        t_sym = time.perf_counter()
        S0 = prices[symbol]
        delta_grid, tte_grid, vol_surface = iv_surfaces[symbol]
        q = 0.0 if not dividend_yields else float(dividend_yields.get(symbol, 0.0))

        effective_tte = max(tte_grid.min(), min(target_tte, tte_grid.max()))
        if effective_tte != target_tte:
            logger.warning(f"[analyze_portfolio] target_tte={target_tte} clamped to {effective_tte} for {symbol}.")

        r_tte = rate_for_tte(effective_tte, r, yield_curve)
        strikes, call_prices = pdf.iv_surface_to_call_prices(
            vol_surface, tte_grid, delta_grid, S0=S0, r=r_tte, q=q, target_tte=effective_tte, cfg=cfg
        )
        strikes_pdf, pdf_values = pdf.extract_pdf(strikes, call_prices, r=r_tte, tte=effective_tte, cfg=cfg)
        returns, pdf_returns = pdf.price_pdf_to_return_pdf(strikes_pdf, pdf_values, S0=S0)

        if use_physical_measure:
            T = effective_tte / 365.0
            target_mean = (r_tte - q + equity_risk_premium) * T
            returns, pdf_returns = pdf.adjust_pdf_physical(returns, pdf_returns, target_mean)

        stock_pdfs[symbol] = (returns, pdf_returns)
        stats[symbol] = pdf.pdf_statistics(returns, pdf_returns)
        logger.info(f"[analyze_portfolio] {symbol} done. Mean: {stats[symbol]['mean']*100:.2f}%, Std: {stats[symbol]['std']*100:.2f}%")
        if cfg and cfg.enable_timing:
            timing[symbol] = time.perf_counter() - t_sym

    # Portfolio PDF
    if len(symbols) == 1:
        sym = symbols[0]
        if positions[sym] <= 0:
            raise ValueError(f"Position for {sym} must be positive (got {positions[sym]})")
        returns, pdf_ret = stock_pdfs[sym]
        pnl_grid = returns * positions[sym] * prices[sym]
        notional = positions[sym] * prices[sym]
        if notional <= 0:
            raise ValueError(f"Notional must be positive (got {notional})")
        portfolio_pdf_vals = pdf_ret / notional
        integral = trapz(portfolio_pdf_vals, pnl_grid)
        if integral > 0:
            portfolio_pdf_vals = portfolio_pdf_vals / integral
        port_pnl, port_pdf = pnl_grid, portfolio_pdf_vals
    else:
        port_pnl, port_pdf = pdf.portfolio_pdf(
            stock_pdfs, positions, prices,
            correlation_matrix=correlation_matrix,
            cfg=cfg,
        )

    stats["portfolio"] = pdf.pdf_statistics(port_pnl, port_pdf)
    logger.info(f"[analyze_portfolio] Portfolio: Mean P&L=${stats['portfolio']['mean']:.2f}, Std=${stats['portfolio']['std']:.2f}")

    return {
        "individual_pdfs": stock_pdfs,
        "portfolio_pdf": (port_pnl, port_pdf),
        "statistics": stats,
        "timing": {"single_symbol_s": timing} if cfg and cfg.enable_timing else {},
    }


MIN_TTE_DAYS = 5.0  # BSM delta is ill-conditioned below this


def _build_surface(positions, prices, iv_surfaces, r, tte_range, n_tte_steps,
                   correlation_matrix=None, dividend_yields=None,
                   yield_curve=None, use_physical_measure=False,
                   equity_risk_premium=0.0, cfg=None):
    """Extract PDFs across a range of TTEs to build a surface."""
    symbols = list(positions.keys())
    tte_start = max(tte_range[0], MIN_TTE_DAYS)
    if tte_range[1] <= tte_start:
        raise ValueError(f"tte_range must end after {tte_start} days (got {tte_range[1]})")
    tte_values = np.linspace(tte_start, tte_range[1], n_tte_steps)

    # For each stock, build a surface: pdf_matrix[tte_idx, return_idx]
    stock_surfaces = {}
    n_return_points = 500

    for symbol in symbols:
        S0 = prices[symbol]
        delta_grid, tte_grid, vol_surface = iv_surfaces[symbol]
        q = 0.0 if not dividend_yields else float(dividend_yields.get(symbol, 0.0))

        logger.info(f"[analyze_portfolio] Building PDF surface for {symbol} across {n_tte_steps} TTEs...")

        # First pass: extract raw PDFs at each TTE to find global return range
        def _compute_slice(tte_val: float):
            effective_tte = max(tte_grid.min(), min(tte_val, tte_grid.max()))
            try:
                r_tte = rate_for_tte(effective_tte, r, yield_curve)
                strikes, call_prices = pdf.iv_surface_to_call_prices(
                    vol_surface, tte_grid, delta_grid, S0=S0, r=r_tte, q=q,
                    target_tte=effective_tte, fast_mode=(cfg.fast_surface if cfg else False), cfg=cfg
                )
                strikes_pdf, pdf_values = pdf.extract_pdf(strikes, call_prices, r=r_tte, tte=effective_tte, cfg=cfg)
                returns, pdf_returns = pdf.price_pdf_to_return_pdf(strikes_pdf, pdf_values, S0=S0)
                if use_physical_measure:
                    T = effective_tte / 365.0
                    target_mean = (r_tte - q + equity_risk_premium) * T
                    returns, pdf_returns = pdf.adjust_pdf_physical(returns, pdf_returns, target_mean)
                return returns, pdf_returns
            except Exception as e:
                logger.warning(f"[analyze_portfolio] Failed PDF at TTE={tte_val:.0f}d for {symbol}: {e}")
                return None

        t0 = time.perf_counter()
        if cfg and cfg.surface_max_workers > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=cfg.surface_max_workers) as executor:
                raw_slices = list(executor.map(_compute_slice, tte_values))
        else:
            raw_slices = [_compute_slice(tte) for tte in tte_values]
        if cfg and cfg.enable_timing:
            timing_symbol = time.perf_counter() - t0
            logger.info(f"[timing] {symbol} raw PDF slices: {timing_symbol:.3f}s")

        # Second pass: ensure all slices are exactly 500 points wide for the 2D parametric mesh
        pdf_slices = []
        ret_slices = []
        for raw in raw_slices:
            if raw is None:
                ret_slices.append(np.linspace(-0.5, 0.5, 500))
                pdf_slices.append(np.zeros(500))
            else:
                returns, pdf_returns = raw
                if len(returns) != 500:
                    f = interp1d(returns, pdf_returns, kind='linear', bounds_error=False, fill_value=0.0)
                    new_returns = np.linspace(returns[0], returns[-1], 500)
                    resampled = np.maximum(f(new_returns), 0)
                    integral = trapz(resampled, new_returns)
                    if integral > 0:
                        resampled = resampled / integral
                    ret_slices.append(new_returns)
                    pdf_slices.append(resampled)
                else:
                    ret_slices.append(returns)
                    pdf_slices.append(pdf_returns)

        pdf_matrix = np.array(pdf_slices)
        ret_matrix = np.array(ret_slices)
        stock_surfaces[symbol] = (tte_values, ret_matrix, pdf_matrix)

    # Portfolio surface: convolve at each TTE
    logger.info(f"[analyze_portfolio] Building portfolio PDF surface across {n_tte_steps} TTEs...")

    # First pass: compute raw portfolio PDFs at each TTE
    def _compute_port_slice(t_idx: int, tte_val: float):
        stock_pdfs_at_tte = {}
        for symbol in symbols:
            _, ret_mat, pdf_mat = stock_surfaces[symbol]
            stock_pdfs_at_tte[symbol] = (ret_mat[t_idx], pdf_mat[t_idx])
        try:
            if len(symbols) == 1:
                sym = symbols[0]
                if positions[sym] <= 0:
                    raise ValueError(f"Position for {sym} must be positive (got {positions[sym]})")
                ret, pdf_ret = stock_pdfs_at_tte[sym]
                pnl = ret * positions[sym] * prices[sym]
                notional = positions[sym] * prices[sym]
                if notional <= 0:
                    raise ValueError(f"Notional must be positive (got {notional})")
                ppdf = pdf_ret / notional
                integral = trapz(ppdf, pnl)
                if integral > 0:
                    ppdf = ppdf / integral
            else:
                pnl, ppdf = pdf.portfolio_pdf(
                    stock_pdfs_at_tte, positions, prices,
                    correlation_matrix=correlation_matrix,
                    cfg=cfg,
                )
            return pnl, ppdf
        except Exception as e:
            logger.warning(f"[analyze_portfolio] Failed portfolio PDF at TTE={tte_val:.0f}d: {e}")
            return None

    t1 = time.perf_counter()
    if cfg and cfg.surface_max_workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=cfg.surface_max_workers) as executor:
            raw_port_slices = list(executor.map(lambda args: _compute_port_slice(args[0], args[1]), list(enumerate(tte_values))))
    else:
        raw_port_slices = [_compute_port_slice(t_idx, tte) for t_idx, tte in enumerate(tte_values)]
    timing_port = None
    if cfg and cfg.enable_timing:
        timing_port = time.perf_counter() - t1
        logger.info(f"[timing] Portfolio PDF slices: {timing_port:.3f}s")

    # Second pass: ensure exactly 500 points wide for the 2D parametric mesh
    port_slices_pnl = []
    port_slices_pdf = []
    for raw in raw_port_slices:
        if raw is None:
            port_slices_pnl.append(np.linspace(-1000, 1000, 500))
            port_slices_pdf.append(np.zeros(500))
        else:
            pnl, ppdf = raw
            if len(pnl) != 500:
                f = interp1d(pnl, ppdf, kind='linear', bounds_error=False, fill_value=0.0)
                new_pnl = np.linspace(pnl[0], pnl[-1], 500)
                resampled = np.maximum(f(new_pnl), 0)
                integral = trapz(resampled, new_pnl)
                if integral > 0:
                    resampled = resampled / integral
                port_slices_pnl.append(new_pnl)
                port_slices_pdf.append(resampled)
            else:
                port_slices_pnl.append(pnl)
                port_slices_pdf.append(ppdf)

    port_matrix_pnl = np.array(port_slices_pnl)
    port_matrix_pdf = np.array(port_slices_pdf)

    return {
        "pdf_surface": stock_surfaces,
        "portfolio_surface": (tte_values, port_matrix_pnl, port_matrix_pdf),
        "timing": {"portfolio_slices_s": timing_port} if cfg and cfg.enable_timing else {},
    }


# Need interp1d in _build_surface
from scipy.interpolate import interp1d
