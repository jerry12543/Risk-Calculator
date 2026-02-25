"""Implied volatility surface construction from raw options data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from scipy.stats import iqr
import logging
from pathlib import Path
import shutil
import json
from datetime import datetime, timezone, timedelta
import hashlib

import option_calculations
from config import RiskConfig, DEFAULT_CONFIG
from rates import rate_for_tte

logger = logging.getLogger(__name__)


def remove_outliers(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove outliers using IQR method (1.5x IQR bounds).

    Args:
        x: Independent variable array.
        y: Dependent variable array (outliers detected here).

    Returns:
        Filtered (x, y) arrays with outliers removed.
    """
    if len(x) == 0 or len(y) == 0:
        return x, y
    q1, q3 = np.percentile(y, [25, 75])
    iqr_value = iqr(y)
    lower_bound = q1 - 1.5 * iqr_value
    upper_bound = q3 + 1.5 * iqr_value
    mask = (y >= lower_bound) & (y <= upper_bound)
    return x[mask], y[mask]


def _iv_cache_path(cfg: RiskConfig, cache_key: str) -> Path:
    root = Path(cfg.iv_cache_dir)
    if not root.is_absolute():
        root = Path(__file__).resolve().parent / root
    return root / f"{cache_key}.npz"


def _load_iv_cache(cfg: RiskConfig, cache_key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if not cfg.iv_cache_enabled:
        return None
    path = _iv_cache_path(cfg, cache_key)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            meta_raw = data["meta"].item()
            meta = json.loads(meta_raw)
            saved_at = datetime.fromisoformat(meta["saved_at"])
            if datetime.now(timezone.utc) - saved_at > timedelta(minutes=cfg.iv_cache_ttl_minutes):
                return None
            return data["delta_grid"], data["tte_grid"], data["vol_surface"]
    except Exception:
        return None


def _save_iv_cache(cfg: RiskConfig, cache_key: str,
                   delta_grid: np.ndarray, tte_grid: np.ndarray, vol_surface: np.ndarray) -> None:
    if not cfg.iv_cache_enabled:
        return
    path = _iv_cache_path(cfg, cache_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"saved_at": datetime.now(timezone.utc).isoformat()}
    np.savez_compressed(path, delta_grid=delta_grid, tte_grid=tte_grid,
                        vol_surface=vol_surface, meta=json.dumps(meta))


def compute_iv_cache_key(
    options_data: pd.DataFrame,
    S0: float,
    r: float,
    q: float,
    yield_curve: dict[float, float] | list[tuple[float, float]] | None,
    symbol: str | None,
    cfg: RiskConfig,
) -> str:
    """Compute a stable cache key from data and config."""
    if not isinstance(options_data, pd.DataFrame):
        raise TypeError("options_data must be a DataFrame for cache key computation")
    data_hash = pd.util.hash_pandas_object(options_data, index=False).values
    h = hashlib.sha256()
    h.update(data_hash.tobytes())
    h.update(str(S0).encode("utf-8"))
    h.update(str(r).encode("utf-8"))
    h.update(str(q).encode("utf-8"))
    if yield_curve is not None:
        h.update(str(sorted(list(yield_curve))).encode("utf-8"))
    h.update(
        json.dumps(
            {
                "n_steps": cfg.n_steps,
                "min_iv": cfg.min_iv,
                "max_iv": cfg.max_iv,
                "iv_precision": cfg.iv_precision,
                "sg_window_iv": cfg.sg_window_iv,
                "sg_polyorder_iv": cfg.sg_polyorder_iv,
                "n_delta_grid": cfg.n_delta_grid,
                "n_tte_grid": cfg.n_tte_grid,
            },
            sort_keys=True,
        ).encode("utf-8")
    )
    digest = h.hexdigest()
    if symbol:
        return f"{symbol.upper()}/{digest}"
    return digest


def purge_iv_cache_for_symbol(symbol: str, cfg: RiskConfig | None = None) -> int:
    """Delete cached IV surfaces for a symbol. Returns files removed."""
    if cfg is None:
        cfg = DEFAULT_CONFIG
    root = Path(cfg.iv_cache_dir)
    if not root.is_absolute():
        root = Path(__file__).resolve().parent / root
    sym_dir = root / symbol.upper()
    if not sym_dir.exists():
        return 0
    count = sum(1 for _ in sym_dir.rglob("*.npz"))
    shutil.rmtree(sym_dir, ignore_errors=True)
    return count


def build_iv_surface(
    options_data: pd.DataFrame,
    S0: float,
    r: float,
    q: float = 0.0,
    yield_curve: dict[float, float] | list[tuple[float, float]] | None = None,
    cache_key: str | None = None,
    cfg: RiskConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build implied volatility surface from raw options data.

    Two-step interpolation:
    1. For each TTE slice: compute IV/Delta, deduplicate, remove outliers,
       interpolate across delta grid, apply Savitzky-Golay smoothing.
    2. For each delta point: interpolate across TTE dimension.

    Args:
        options_data: Cleaned options DataFrame (columns: strike, mid, type, TTE (days), expiration).
        S0: Current stock price.
        r: Risk-free rate (annualized).
        q: Dividend yield (annualized).
        yield_curve: Optional term structure of rates as (tte_days, rate) pairs.
        cfg: Configuration parameters.

    Returns:
        (delta_grid, tte_grid, vol_surface) where:
            delta_grid: shape (n_delta,) from -1 to 1
            tte_grid: shape (n_tte,) from min to max TTE in days
            vol_surface: shape (n_tte, n_delta)
    """
    if cfg is None:
        cfg = DEFAULT_CONFIG

    if options_data is None or len(options_data) == 0:
        raise ValueError("No options rows available to build IV surface.")

    if cache_key:
        cached = _load_iv_cache(cfg, cache_key)
        if cached is not None:
            return cached

    logger.info("[build_iv_surface] Computing IV and Delta for all options...")
    options_for_iv = options_data.copy()
    if yield_curve is not None:
        options_for_iv["r"] = options_for_iv["TTE (days)"].apply(
            lambda d: rate_for_tte(float(d), r, yield_curve)
        )

    options_with_iv = option_calculations.fillDFIVDelta(
        options_for_iv, N=cfg.n_steps, S0=S0, r=r, q=q,
        minIV=cfg.min_iv, maxIV=cfg.max_iv, IVPrecision=cfg.iv_precision
    )

    # Filter invalid IV/Delta rows to avoid contaminating the surface
    options_with_iv = options_with_iv.replace([np.inf, -np.inf], np.nan)
    options_with_iv = options_with_iv.dropna(subset=["IV", "Delta", "TTE (days)"])
    options_with_iv = options_with_iv[
        (options_with_iv["IV"] > 0) &
        (options_with_iv["Delta"] >= -1) & (options_with_iv["Delta"] <= 1)
    ]

    if options_with_iv.empty:
        raise ValueError("No valid IV/Delta points available after filtering.")

    deltas = np.array(options_with_iv["Delta"])
    times_to_expiry = np.array(options_with_iv["TTE (days)"])
    implied_vols = np.array(options_with_iv["IV"])

    unique_ttes = np.sort(np.unique(times_to_expiry))
    if unique_ttes.size == 0:
        raise ValueError("No valid TTE values available for IV surface construction.")
    delta_grid = np.linspace(-1, 1, cfg.n_delta_grid)
    tte_grid = np.linspace(unique_ttes.min(), unique_ttes.max(), cfg.n_tte_grid)

    logger.info(f"[build_iv_surface] Building surface: {len(unique_ttes)} TTE slices, {cfg.n_delta_grid} delta points, {cfg.n_tte_grid} TTE grid points.")

    # Step 1: interpolate IV vs Delta for each TTE
    tte_slices = {}
    for tte in unique_ttes:
        mask = times_to_expiry == tte
        tte_deltas = deltas[mask]
        tte_ivs = implied_vols[mask]

        # Handle duplicate deltas by averaging
        tte_deltas_unique, indices = np.unique(tte_deltas, return_inverse=True)
        tte_ivs_unique = np.bincount(indices, weights=tte_ivs) / np.bincount(indices)

        # Remove outliers (skip if too few points)
        if len(tte_deltas_unique) < 2:
            continue
        if len(tte_deltas_unique) < 4:
            tte_deltas_clean, tte_ivs_clean = tte_deltas_unique, tte_ivs_unique
        else:
            tte_deltas_clean, tte_ivs_clean = remove_outliers(tte_deltas_unique, tte_ivs_unique)

        if len(tte_deltas_clean) < 2:
            continue

        # Sort by delta
        sort_idx = np.argsort(tte_deltas_clean)
        tte_deltas_clean = tte_deltas_clean[sort_idx]
        tte_ivs_clean = tte_ivs_clean[sort_idx]

        # Interpolate across delta grid (flat extension at boundaries, not extrapolation)
        f = interp1d(tte_deltas_clean, tte_ivs_clean, kind='linear',
                     bounds_error=False, fill_value=(tte_ivs_clean[0], tte_ivs_clean[-1]))
        ivs = f(delta_grid)

        # Apply Savitzky-Golay filter, clamp IV >= 0
        window = min(cfg.sg_window_iv, len(ivs))
        if window % 2 == 0:
            window -= 1
        if window >= cfg.sg_polyorder_iv + 2:
            tte_slices[tte] = np.maximum(savgol_filter(ivs, window, cfg.sg_polyorder_iv), 0)
        else:
            tte_slices[tte] = np.maximum(ivs, 0)

    if len(tte_slices) == 1:
        only_tte = next(iter(tte_slices.keys()))
        tte_slices[only_tte + 1e-6] = tte_slices[only_tte].copy()
        logger.warning("[build_iv_surface] Only 1 valid TTE slice; duplicating for surface build.")
    if len(tte_slices) < 2:
        raise ValueError("Not enough valid TTE slices to build IV surface. Need at least 2.")

    # Step 2: interpolate across maturities for each delta
    vol_surface = np.zeros((len(tte_grid), len(delta_grid)))
    tte_keys = sorted(tte_slices.keys())
    for i in range(len(delta_grid)):
        tte_values = []
        iv_values = []
        for tte in tte_keys:
            tte_values.append(tte)
            iv_values.append(tte_slices[tte][i])

        iv_values = np.array(iv_values)
        f = interp1d(tte_values, iv_values, kind='linear',
                     bounds_error=False, fill_value=(iv_values[0], iv_values[-1]))
        vol_surface[:, i] = np.maximum(f(tte_grid), 0)

    # Step 3: smooth along TTE axis to eliminate ridges between maturities
    tte_window = min(cfg.sg_window_iv, len(tte_grid))
    if tte_window % 2 == 0:
        tte_window -= 1
    if tte_window >= cfg.sg_polyorder_iv + 2:
        vol_surface = np.maximum(savgol_filter(vol_surface, tte_window, cfg.sg_polyorder_iv, axis=0), 0)

    # Step 4: apply no-arbitrage constraints (calendar arbitrage)
    # Total variance (w = sigma^2 * T) must be monotonically non-decreasing with TTE
    tte_years = tte_grid / 365.0
    # Reshape tte_years to broadcast across delta dimension (n_tte, 1) * (n_tte, n_delta)
    total_variance = (vol_surface ** 2) * tte_years[:, np.newaxis]
    
    # Enforce monotonicity along the TTE axis (axis=0)
    total_variance = np.maximum.accumulate(total_variance, axis=0)
    
    # Convert back to implied volatility
    with np.errstate(divide='ignore', invalid='ignore'):
        # where tte_years is 0, this might produce nan/inf, so we use max(T, 1e-6)
        safe_tte = np.maximum(tte_years[:, np.newaxis], 1e-6)
        vol_surface = np.sqrt(total_variance / safe_tte)
    vol_surface = np.nan_to_num(vol_surface, nan=0.0, posinf=0.0, neginf=0.0)

    logger.info("[build_iv_surface] IV surface construction complete.")
    if cache_key:
        _save_iv_cache(cfg, cache_key, delta_grid, tte_grid, vol_surface)
    return delta_grid, tte_grid, vol_surface
