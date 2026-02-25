"""Breeden-Litzenberger PDF extraction and portfolio convolution."""

import numpy as np
trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))

from scipy.interpolate import interp1d
from scipy.signal import fftconvolve
from scipy.signal import savgol_filter
from scipy.stats import norm
import logging

import option_calculations
from config import RiskConfig, DEFAULT_CONFIG

logger = logging.getLogger(__name__)


def iv_surface_to_call_prices(
    vol_surface: np.ndarray,
    tte_grid: np.ndarray,
    delta_grid: np.ndarray,
    S0: float,
    r: float,
    target_tte: float,
    q: float = 0.0,
    cfg: RiskConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert IV surface to European call prices on a uniform strike grid.

    Steps:
    1. Interpolate the IV surface at target_tte to get IV(delta) curve.
    2. For each delta, use DeltaToStrike() to map delta -> strike.
    3. Interpolate (strike, IV) pairs onto a uniform strike grid.
    4. Price each (strike, IV) pair as a European call using binomial TRG.

    Args:
        vol_surface: IV surface, shape (n_tte, n_delta).
        tte_grid: TTE values in days, shape (n_tte,).
        delta_grid: Delta values, shape (n_delta,).
        S0: Current stock price.
        r: Risk-free rate (annualized).
        target_tte: Target time-to-expiration in days.
        q: Dividend yield (annualized).
        cfg: Configuration parameters.

    Returns:
        (strikes, call_prices) both shape (num_strikes,).
    """
    if cfg is None:
        cfg = DEFAULT_CONFIG

    T = target_tte / 365.0

    # Interpolate IV surface at target TTE (flat boundary, no extrapolation)
    iv_at_target = np.zeros(len(delta_grid))
    for i in range(len(delta_grid)):
        col = vol_surface[:, i]
        f = interp1d(tte_grid, col, kind='linear',
                     bounds_error=False, fill_value=(col[0], col[-1]))
        iv_at_target[i] = max(f(target_tte), 0.001)

    # Use call deltas in a reasonable range for strike mapping
    # Very high delta (~1) maps to near-zero strikes (deep ITM), distorting tails
    # Very low delta (~0) maps to extreme OTM strikes
    call_mask = (delta_grid > 0.05) & (delta_grid < 0.95)
    call_deltas = delta_grid[call_mask]
    call_ivs = iv_at_target[call_mask]

    # Map each delta to a strike price
    logger.info(f"[iv_surface_to_call_prices] Mapping {len(call_deltas)} deltas to strikes...")
    strike_iv_pairs = []
    for delta, iv in zip(call_deltas, call_ivs):
        model = option_calculations.binomial_model(
            S0=S0, K=S0, T=T, r=r, sigma=float(iv), N=cfg.n_steps,
            q=q, option_type='call', american=False
        )
        try:
            strike = model.DeltaToStrike(float(delta), tolerance=1e-2)
            strike_iv_pairs.append((strike, float(iv)))
        except Exception:
            continue

    if len(strike_iv_pairs) < 4:
        raise ValueError("Not enough valid delta-to-strike mappings to build call price curve.")

    strikes_raw, ivs_raw = zip(*sorted(strike_iv_pairs))
    strikes_raw = np.array(strikes_raw)
    ivs_raw = np.array(ivs_raw)

    # Remove duplicates
    unique_mask = np.diff(strikes_raw, prepend=-np.inf) > 0
    strikes_raw = strikes_raw[unique_mask]
    ivs_raw = ivs_raw[unique_mask]

    # Create uniform strike grid, symmetrized around S0 to avoid mean bias
    k_min = strikes_raw.min()
    k_max = strikes_raw.max()
    half_range = min(S0 - k_min, k_max - S0)
    k_min = S0 - half_range
    k_max = S0 + half_range
    strikes = np.linspace(k_min, k_max, cfg.n_strike_grid)

    # Pad strike-IV data with flat extension points to stabilize cubic at boundaries
    dk = strikes_raw[-1] - strikes_raw[0]
    strikes_padded = np.concatenate([[strikes_raw[0] - 0.1 * dk], strikes_raw, [strikes_raw[-1] + 0.1 * dk]])
    ivs_padded = np.concatenate([[ivs_raw[0]], ivs_raw, [ivs_raw[-1]]])

    # Interpolate IV onto uniform grid (flat fill, no extrapolation)
    f_iv = interp1d(strikes_padded, ivs_padded, kind='cubic',
                    bounds_error=False, fill_value=(ivs_raw[0], ivs_raw[-1]))
    ivs_uniform = np.maximum(f_iv(strikes), 0.001)

    # Price European calls using vectorized Black-Scholes (replaces binomial loop)
    logger.info(f"[iv_surface_to_call_prices] Pricing {cfg.n_strike_grid} calls on uniform strike grid [{k_min:.1f}, {k_max:.1f}]...")
    d1 = (np.log(S0 / strikes) + (r - q + 0.5 * ivs_uniform**2) * T) / (ivs_uniform * np.sqrt(T))
    d2 = d1 - ivs_uniform * np.sqrt(T)
    call_prices = S0 * np.exp(-q * T) * norm.cdf(d1) - strikes * np.exp(-r * T) * norm.cdf(d2)

    return strikes, call_prices


def extract_pdf(
    strikes: np.ndarray,
    call_prices: np.ndarray,
    r: float,
    tte: float,
    cfg: RiskConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply Breeden-Litzenberger formula to extract risk-neutral PDF.

    f_Q(K, tau) = e^(r*tau) * d2C/dK2

    Uses central finite differences for the second derivative,
    then applies Savitzky-Golay smoothing to reduce noise.

    Args:
        strikes: Uniform strike grid, shape (n,).
        call_prices: Call prices at each strike, shape (n,).
        r: Risk-free rate (annualized).
        tte: Time to expiration in days.
        cfg: Configuration parameters.

    Returns:
        (strikes_interior, pdf_values) with boundary points trimmed.
    """
    if cfg is None:
        cfg = DEFAULT_CONFIG

    tau = tte / 365.0
    dK = strikes[1] - strikes[0]

    # Lightly smooth call prices before differentiating — the second derivative
    # is extremely sensitive to noise. Use a smaller window than for the PDF
    # since call prices are already mostly smooth (monotone decreasing in K).
    cp_window = min(15, len(call_prices))
    if cp_window % 2 == 0:
        cp_window -= 1
    if cp_window >= 4:
        call_prices = savgol_filter(call_prices, cp_window, 3)

    # Central finite difference: d2C/dK2
    d2C = (call_prices[2:] - 2 * call_prices[1:-1] + call_prices[:-2]) / (dK ** 2)

    # Breeden-Litzenberger: multiply by e^(r*tau)
    pdf_raw = np.exp(r * tau) * d2C

    # Clamp negatives to zero (can arise from numerical noise)
    pdf_raw = np.maximum(pdf_raw, 0)

    # Smooth with Savitzky-Golay filter
    window = min(cfg.sg_window_pdf, len(pdf_raw))
    if window % 2 == 0:
        window -= 1
    if window >= cfg.sg_polyorder_pdf + 2:
        pdf_raw = np.maximum(savgol_filter(pdf_raw, window, cfg.sg_polyorder_pdf), 0)

    strikes_interior = strikes[1:-1]

    # Trim 5% from each edge to remove boundary artifacts from interpolation
    trim = max(1, len(pdf_raw) // 20)
    pdf_raw = pdf_raw[trim:-trim]
    strikes_interior = strikes_interior[trim:-trim]

    # Normalize so PDF integrates to 1
    integral = trapz(pdf_raw, strikes_interior)
    if integral > 0:
        pdf_raw = pdf_raw / integral

    logger.info(f"[extract_pdf] PDF extracted: {len(strikes_interior)} points, integral before normalization: {integral:.4f}")
    return strikes_interior, pdf_raw


def price_pdf_to_return_pdf(
    strikes: np.ndarray,
    pdf: np.ndarray,
    S0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert price-space PDF to return-space PDF.

    return = (K - S0) / S0 (percentage change)
    Change of variables: f_return(ret) = f_price(S0 * (1 + ret)) * S0

    Args:
        strikes: Strike prices.
        pdf: PDF values in price space.
        S0: Current stock price.

    Returns:
        (returns, pdf_returns) in return (percentage change) space.
    """
    if S0 <= 0:
        raise ValueError(f"S0 must be strictly positive for return PDF transformation (got {S0})")

    returns = (strikes - S0) / S0
    pdf_returns = pdf * S0

    # Re-normalize
    integral = trapz(pdf_returns, returns)
    if integral > 0:
        pdf_returns = pdf_returns / integral

    return returns, pdf_returns


def adjust_pdf_physical(
    returns: np.ndarray,
    pdf: np.ndarray,
    target_mean: float,
    max_iter: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Tilt a PDF to match a target mean return using exponential tilting.

    If the target mean is outside the achievable range, falls back to
    a simple mean shift of the return grid.
    """
    current_mean = trapz(returns * pdf, returns)
    if abs(current_mean - target_mean) < 1e-8:
        return returns, pdf

    def _tilted_mean(theta: float) -> float:
        w = pdf * np.exp(theta * returns)
        integral = trapz(w, returns)
        if integral <= 0:
            return current_mean
        w = w / integral
        return trapz(returns * w, returns)

    low, high = -50.0, 50.0
    m_low, m_high = _tilted_mean(low), _tilted_mean(high)
    if not (min(m_low, m_high) <= target_mean <= max(m_low, m_high)):
        shift = target_mean - current_mean
        return returns + shift, pdf

    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        m_mid = _tilted_mean(mid)
        if m_mid < target_mean:
            low = mid
        else:
            high = mid

    theta = 0.5 * (low + high)
    w = pdf * np.exp(theta * returns)
    integral = trapz(w, returns)
    if integral > 0:
        w = w / integral
    return returns, w


def portfolio_pdf(
    stock_pdfs: dict[str, tuple[np.ndarray, np.ndarray]],
    positions: dict[str, int],
    prices: dict[str, float],
    correlation_matrix: np.ndarray | None = None,
    cfg: RiskConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Combine individual stock return PDFs into a portfolio P&L PDF.

    When correlation_matrix is provided, uses a Gaussian copula to model
    dependence between stock returns. Otherwise falls back to convolution
    (which assumes independence).

    Args:
        stock_pdfs: {symbol: (returns, pdf_returns)} for each stock.
        positions: {symbol: num_shares}.
        prices: {symbol: current_price}.
        correlation_matrix: Correlation matrix of shape (n_stocks, n_stocks).
            If None, uses independence-assuming convolution.
        cfg: Configuration parameters.

    Returns:
        (pnl_grid, portfolio_pdf_values)
    """
    if cfg is None:
        cfg = DEFAULT_CONFIG

    if correlation_matrix is not None and len(positions) > 1:
        return _portfolio_pdf_copula(
            stock_pdfs, positions, prices, correlation_matrix,
            cfg=cfg,
        )

    return _portfolio_pdf_convolve(stock_pdfs, positions, prices)


def _portfolio_pdf_convolve(
    stock_pdfs: dict[str, tuple[np.ndarray, np.ndarray]],
    positions: dict[str, int],
    prices: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Combine PDFs via convolution (assumes independence)."""
    pnl_pdfs = []

    for symbol in positions:
        returns, pdf_ret = stock_pdfs[symbol]
        n_shares = positions[symbol]
        price = prices[symbol]
        
        if n_shares <= 0:
            raise ValueError(f"Position for {symbol} must be positive (got {n_shares})")
        if price <= 0:
            raise ValueError(f"Price for {symbol} must be positive (got {price})")

        notional = n_shares * price

        # Convert returns to dollar P&L
        pnl = returns * notional
        if len(pnl) < 2:
            raise ValueError(f"Insufficient grid points for {symbol} P&L PDF")
        dpnl = pnl[1] - pnl[0]
        if dpnl <= 0:
            raise ValueError(f"Non-positive grid spacing for {symbol} (dpnl={dpnl})")

        # Scale PDF: f_pnl(x) = f_ret(x / notional) / notional
        pdf_pnl = pdf_ret / notional

        pnl_pdfs.append((pnl, pdf_pnl, dpnl))

    # Resample all PDFs onto a common grid spacing to ensure valid convolution
    dp = min(item[2] for item in pnl_pdfs)
    resampled = []
    for pnl, pdf_pnl, _ in pnl_pdfs:
        grid = np.arange(pnl[0], pnl[-1] + 0.5 * dp, dp)
        f = interp1d(pnl, pdf_pnl, kind="linear", bounds_error=False, fill_value=0.0)
        pdf_new = np.maximum(f(grid), 0)
        integral = trapz(pdf_new, grid)
        if integral > 0:
            pdf_new = pdf_new / integral
        resampled.append((grid, pdf_new))

    # Sequential convolution
    combined_pnl, combined_pdf = resampled[0][0], resampled[0][1]

    for i in range(1, len(resampled)):
        pnl_b, pdf_b = resampled[i]

        # Convolve (FFT for larger arrays)
        if len(combined_pdf) * len(pdf_b) > 1_000_000:
            conv = fftconvolve(combined_pdf, pdf_b, mode='full')
        else:
            conv = np.convolve(combined_pdf, pdf_b, mode='full')

        # Build new P&L grid
        new_min = combined_pnl[0] + pnl_b[0]
        new_grid = new_min + np.arange(len(conv)) * dp

        # Scale by grid spacing to maintain proper PDF
        conv = conv * dp

        combined_pnl = new_grid
        combined_pdf = conv

    # Normalize
    integral = trapz(combined_pdf, combined_pnl)
    if integral > 0:
        combined_pdf = combined_pdf / integral

    logger.info(f"[portfolio_pdf] Combined {len(positions)} stocks via convolution with {len(combined_pnl)} points.")
    return combined_pnl, combined_pdf


def _portfolio_pdf_copula(
    stock_pdfs: dict[str, tuple[np.ndarray, np.ndarray]],
    positions: dict[str, int],
    prices: dict[str, float],
    correlation_matrix: np.ndarray,
    cfg: RiskConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine PDFs using a Gaussian copula to model correlation.

    Algorithm:
    1. Build marginal CDF/inverse-CDF from each stock's return PDF.
    2. Cholesky decompose the correlation matrix.
    3. Generate correlated normal samples, transform to uniform via Phi.
    4. Map through inverse marginal CDFs to get correlated returns.
    5. Compute portfolio P&L and estimate PDF via KDE.

    Args:
        stock_pdfs: {symbol: (returns, pdf_returns)} for each stock.
        positions: {symbol: num_shares}.
        prices: {symbol: current_price}.
        correlation_matrix: Correlation matrix
        cfg: Configuration parameters

    Returns:
        (pnl_grid, pdf)
    """
    if cfg is None:
        cfg = DEFAULT_CONFIG

    symbols = list(positions.keys())
    n_stocks = len(symbols)

    logger.info(f"[_portfolio_pdf_copula] Generating {cfg.n_copula_samples} correlated return samples for {n_stocks} stocks.")
    
    # 1. Marginal CDFs and inverse CDFs
    inverse_cdfs = {}
    for sym in symbols:
        returns, pdf_ret = stock_pdfs[sym]
        # Ensure dx is positive for cumsum
        dx = returns[1] - returns[0] if len(returns) > 1 else 1.0
        cdf_k = np.cumsum(pdf_ret) * dx
        # Normalize CDF to end at 1 (handle potential numerical errors)
        if cdf_k[-1] > 0:
            cdf_k = cdf_k / cdf_k[-1]
        # Clamp to (epsilon, 1-epsilon) to avoid inf in inverse
        cdf_k = np.clip(cdf_k, 1e-10, 1 - 1e-10)
        # Remove duplicate CDF values for monotonicity
        unique_mask = np.diff(cdf_k, prepend=-1) > 0
        inverse_cdfs[sym] = interp1d(
            cdf_k[unique_mask], returns[unique_mask],
            kind='linear', bounds_error=False,
            fill_value=(returns[unique_mask][0], returns[unique_mask][-1])
        )

    # 2. Correlated normal samples via Cholesky
    rng = np.random.default_rng(cfg.copula_seed)
    z = rng.standard_normal((n_stocks, cfg.n_copula_samples))
    try:
        L = np.linalg.cholesky(correlation_matrix)
    except np.linalg.LinAlgError:
        logger.warning("Correlation matrix not positive definite. Using nearest PD matrix or falling back.")
        # Super simple nearest-PD hack for robustness
        eigvals, eigvecs = np.linalg.eigh(correlation_matrix)
        eigvals = np.maximum(eigvals, 1e-8)
        correlation_matrix = eigvecs @ np.diag(eigvals) @ eigvecs.T
        # Re-normalize to have 1s on diagonal
        d = np.diag(correlation_matrix)
        correlation_matrix = correlation_matrix / np.sqrt(np.outer(d, d))
        L = np.linalg.cholesky(correlation_matrix)

    # Generate correlated normal samples
    Z_corr = L @ z

    # 3. Transform to uniform via standard normal CDF
    U = norm.cdf(Z_corr)

    # 4. Map through inverse marginal CDFs to get correlated returns
    correlated_returns = np.zeros((n_stocks, cfg.n_copula_samples))
    for i, sym in enumerate(symbols):
        correlated_returns[i, :] = inverse_cdfs[sym](U[i, :])

    # 5. Compute portfolio P&L for each sample
    notionals = np.array([positions[sym] * prices[sym] for sym in symbols])
    # pnl_samples = correlated_returns @ notionals # This was for (n_samples, n_stocks) * (n_stocks,)
    # Now it's (n_stocks, n_samples) * (n_stocks,) -> sum over stocks for each sample
    sample_pnls = correlated_returns * notionals[:, np.newaxis]
    pnl_samples = np.sum(sample_pnls, axis=0)

    # 6. Build PDF from samples using histogram and fast gaussian filter
    min_pnl, max_pnl = np.min(pnl_samples), np.max(pnl_samples)
    # Extend range slightly to avoid edge effects
    margin = (max_pnl - min_pnl) * 0.05
    
    # Create a grid of points spanning the range
    pnl_grid = np.linspace(min_pnl - margin, max_pnl + margin, cfg.n_copula_grid)
    
    # Construct bin edges such that pnl_grid points act exactly as the bin centers
    dp = pnl_grid[1] - pnl_grid[0]
    bin_edges = np.concatenate([pnl_grid - dp / 2, [pnl_grid[-1] + dp / 2]])
    
    # Compute the empirical density via a fast histogram (O(N))
    hist, _ = np.histogram(pnl_samples, bins=bin_edges, density=True)
    
    # Smooth the histogram to approximate the KDE continuous output
    from scipy.ndimage import gaussian_filter1d
    pdf_vals = gaussian_filter1d(hist, sigma=2.0)

    # Normalize
    integral = trapz(pdf_vals, pnl_grid)
    if integral > 0:
        pdf_vals = pdf_vals / integral

    logger.info(
        f"[_portfolio_pdf_copula] Combined {n_stocks} stocks via Gaussian copula "
        f"({cfg.n_copula_samples} samples) into portfolio PDF with {cfg.n_copula_grid} points."
    )
    return pnl_grid, pdf_vals


def pdf_statistics(grid: np.ndarray, pdf: np.ndarray) -> dict:
    """
    Compute summary statistics from a PDF.

    Args:
        grid: Support of the PDF (e.g., returns or P&L values).
        pdf: PDF values at each grid point.

    Returns:
        Dict with mean, std, skew, kurtosis, percentiles, VaR, CVaR.
    """
    dx = grid[1] - grid[0] if len(grid) > 1 else 1.0

    # Moments
    mean = trapz(grid * pdf, grid)
    var = trapz((grid - mean) ** 2 * pdf, grid)
    std = np.sqrt(max(var, 0))

    skew = trapz((grid - mean) ** 3 * pdf, grid) / (std ** 3) if std > 0 else 0.0
    kurt = trapz((grid - mean) ** 4 * pdf, grid) / (std ** 4) if std > 0 else 0.0

    # CDF for percentiles and VaR
    cdf = np.cumsum(pdf) * dx
    cdf = cdf / cdf[-1]  # ensure ends at 1

    percentile_levels = [1, 5, 25, 50, 75, 95, 99]
    percentiles = {}
    for p in percentile_levels:
        idx = np.searchsorted(cdf, p / 100.0)
        idx = min(idx, len(grid) - 1)
        percentiles[f"p{p}"] = grid[idx]

    # VaR (loss at confidence level, sign convention: positive = loss)
    var_95 = -percentiles["p5"]
    var_99 = -percentiles["p1"]

    # CVaR (expected shortfall): E[loss | loss > VaR]
    mask_95 = grid <= percentiles["p5"]
    mask_99 = grid <= percentiles["p1"]

    if pdf[mask_95].sum() > 0:
        cvar_95 = -trapz(grid[mask_95] * pdf[mask_95], grid[mask_95]) / trapz(pdf[mask_95], grid[mask_95])
    else:
        cvar_95 = var_95

    if pdf[mask_99].sum() > 0:
        cvar_99 = -trapz(grid[mask_99] * pdf[mask_99], grid[mask_99]) / trapz(pdf[mask_99], grid[mask_99])
    else:
        cvar_99 = var_99

    return {
        "mean": mean,
        "std": std,
        "skew": skew,
        "kurtosis": kurt,
        **percentiles,
        "VaR_95": var_95,
        "VaR_99": var_99,
        "CVaR_95": cvar_95,
        "CVaR_99": cvar_99,
    }
