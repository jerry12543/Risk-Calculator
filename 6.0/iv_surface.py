"""Implied volatility surface construction from raw options data."""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from scipy.stats import iqr
import logging

import option_calculations

logger = logging.getLogger(__name__)


def remove_outliers(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove outliers using IQR method (1.5x IQR bounds).

    Args:
        x: Independent variable array.
        y: Dependent variable array (outliers detected here).

    Returns:
        Filtered (x, y) arrays with outliers removed.
    """
    q1, q3 = np.percentile(y, [25, 75])
    iqr_value = iqr(y)
    lower_bound = q1 - 1.5 * iqr_value
    upper_bound = q3 + 1.5 * iqr_value
    mask = (y >= lower_bound) & (y <= upper_bound)
    return x[mask], y[mask]


def build_iv_surface(
    options_data: pd.DataFrame,
    S0: float,
    r: float,
    N: int = 100,
    min_iv: float = 0.0,
    max_iv: float = 5.0,
    iv_precision: int = 4,
    sg_window: int = 11,
    sg_polyorder: int = 2,
    n_delta: int = 100,
    n_tte: int = 50,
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
        N: Binomial tree steps.
        min_iv: IV search lower bound.
        max_iv: IV search upper bound.
        iv_precision: Decimal places for IV search.
        sg_window: Savitzky-Golay filter window size (must be odd).
        sg_polyorder: Savitzky-Golay polynomial order.
        n_delta: Number of points in delta grid.
        n_tte: Number of points in TTE grid.

    Returns:
        (delta_grid, tte_grid, vol_surface) where:
            delta_grid: shape (n_delta,) from -1 to 1
            tte_grid: shape (n_tte,) from min to max TTE in days
            vol_surface: shape (n_tte, n_delta)
    """
    logger.info("[build_iv_surface] Computing IV and Delta for all options...")
    options_with_iv = option_calculations.fillDFIVDelta(
        options_data.copy(), N=N, S0=S0, r=r,
        minIV=min_iv, maxIV=max_iv, IVPrecision=iv_precision
    )

    # Filter invalid IV/Delta rows to avoid contaminating the surface
    options_with_iv = options_with_iv.replace([np.inf, -np.inf], np.nan)
    options_with_iv = options_with_iv.dropna(subset=["IV", "Delta", "TTE (days)"])
    options_with_iv = options_with_iv[
        (options_with_iv["IV"] > 0) &
        (options_with_iv["Delta"] >= -1) & (options_with_iv["Delta"] <= 1)
    ]

    deltas = np.array(options_with_iv["Delta"])
    times_to_expiry = np.array(options_with_iv["TTE (days)"])
    implied_vols = np.array(options_with_iv["IV"])

    unique_ttes = np.sort(np.unique(times_to_expiry))
    delta_grid = np.linspace(-1, 1, n_delta)
    tte_grid = np.linspace(unique_ttes.min(), unique_ttes.max(), n_tte)

    logger.info(f"[build_iv_surface] Building surface: {len(unique_ttes)} TTE slices, {n_delta} delta points, {n_tte} TTE grid points.")

    # Step 1: interpolate IV vs Delta for each TTE
    tte_slices = {}
    for tte in unique_ttes:
        mask = times_to_expiry == tte
        tte_deltas = deltas[mask]
        tte_ivs = implied_vols[mask]

        # Handle duplicate deltas by averaging
        tte_deltas_unique, indices = np.unique(tte_deltas, return_inverse=True)
        tte_ivs_unique = np.bincount(indices, weights=tte_ivs) / np.bincount(indices)

        # Remove outliers
        if len(tte_deltas_unique) < 4:
            continue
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
        window = min(sg_window, len(ivs))
        if window % 2 == 0:
            window -= 1
        if window >= sg_polyorder + 2:
            tte_slices[tte] = np.maximum(savgol_filter(ivs, window, sg_polyorder), 0)
        else:
            tte_slices[tte] = np.maximum(ivs, 0)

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
    tte_window = min(sg_window, len(tte_grid))
    if tte_window % 2 == 0:
        tte_window -= 1
    if tte_window >= sg_polyorder + 2:
        vol_surface = np.maximum(savgol_filter(vol_surface, tte_window, sg_polyorder, axis=0), 0)

    logger.info("[build_iv_surface] IV surface construction complete.")
    return delta_grid, tte_grid, vol_surface
