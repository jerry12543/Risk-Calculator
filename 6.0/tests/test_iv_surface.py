"""Tests for iv_surface module."""

import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import iv_surface
from config import RiskConfig
import option_calculations


class TestRemoveOutliers:
    """Test IQR-based outlier removal."""

    def test_removes_known_outlier(self):
        """Extreme outlier should be removed."""
        x = np.arange(10, dtype=float)
        y = np.array([1, 2, 3, 2, 3, 2, 3, 2, 3, 100.0])
        x_clean, y_clean = iv_surface.remove_outliers(x, y)
        assert 100.0 not in y_clean
        assert len(x_clean) == len(y_clean)

    def test_preserves_normal_data(self):
        """Data without outliers should be preserved."""
        x = np.arange(20, dtype=float)
        y = np.random.default_rng(42).normal(5, 1, 20)
        x_clean, y_clean = iv_surface.remove_outliers(x, y)
        # Most or all data should survive
        assert len(x_clean) >= 15

    def test_xy_alignment(self):
        """x and y should remain aligned after filtering."""
        x = np.array([10, 20, 30, 40, 50], dtype=float)
        y = np.array([1.0, 2.0, 3.0, 2.0, 50.0])  # 50 is outlier
        x_clean, y_clean = iv_surface.remove_outliers(x, y)
        # The outlier was at index 4 (x=50, y=50)
        assert 50.0 not in x_clean
        assert 50.0 not in y_clean
        # Remaining pairs should match
        for xv, yv in zip(x_clean, y_clean):
            idx = np.where(x == xv)[0][0]
            assert y[idx] == yv

    def test_empty_input(self):
        """Empty arrays should return empty arrays."""
        x = np.array([])
        y = np.array([])
        x_clean, y_clean = iv_surface.remove_outliers(x, y)
        assert len(x_clean) == 0
        assert len(y_clean) == 0

    def test_identical_values(self):
        """All identical y-values should have IQR=0, all preserved."""
        x = np.arange(5, dtype=float)
        y = np.ones(5) * 3.0
        x_clean, y_clean = iv_surface.remove_outliers(x, y)
        assert len(x_clean) == 5

class TestNoArbitrageConstraints:
    """Test calendar arbitrage constraints on the IV surface."""

    def test_calendar_arbitrage_prevented(self):
        """Total variance should be monotonically non-decreasing with TTE."""
        # Create a mock dataframe that would result in calendar arbitrage
        # Shorter TTE (30 days) has much higher IV than longer TTE (60 days)
        # Var(30) = (0.50^2) * 30/365 = 0.0205
        # Var(60) = (0.20^2) * 60/365 = 0.0065
        # This implies negative forward variance!
        
        today = pd.Timestamp.today().normalize()
        exp_30 = today + pd.Timedelta(days=30)
        exp_60 = today + pd.Timedelta(days=60)
        
        points = []
        for strike in [90, 95, 100, 105, 110]:
            # Generate options with known IVs by pricing them using BS
            from tests.conftest import bs_call_price
            
            # High IV for ST
            price_30 = bs_call_price(100.0, strike, 30.0/365.0, 0.05, 0.50)
            points.append((strike, price_30, "Call", 30, exp_30))
            
            # Low IV for LT
            price_60 = bs_call_price(100.0, strike, 60.0/365.0, 0.05, 0.20)
            points.append((strike, price_60, "Call", 60, exp_60))
            
        df = pd.DataFrame(points, columns=["strike", "mid", "type", "TTE (days)", "expiration"])
        df['type'] = df['type'].astype('category')
        
        # Build surface 
        cfg = RiskConfig(n_steps=100, n_delta_grid=10, n_tte_grid=10)
        delta_grid, tte_grid, vol_surface = iv_surface.build_iv_surface(
            df, S0=100.0, r=0.05, cfg=cfg
        )
        
        # Check calendar arbitrage constraint
        tte_years = tte_grid / 365.0
        total_variance = (vol_surface ** 2) * tte_years[:, np.newaxis]
        
        # Along the TTE axis (axis=0), differences should be >= 0 (monotonically non-decreasing)
        diffs = np.diff(total_variance, axis=0)
        
        # Allow a tiny numerical tolerance for floating point math
        assert np.all(diffs >= -1e-10), f"Negative forward variance detected: min diff = {diffs.min()}"
        
        # We also know it should have actively constrained the 60-day to equal the 30-day
        # meaning at least some diffs should be basically exactly zero now.
        assert np.any(np.abs(diffs) < 1e-10), "Expected the constraint to actively clip some variances to zero-growth."


class TestIVSurfaceCache:
    """Test IV surface caching."""

    def test_cache_hit(self, tmp_path, monkeypatch):
        today = pd.Timestamp.today().normalize()
        exp_30 = today + pd.Timedelta(days=30)
        exp_60 = today + pd.Timedelta(days=60)

        points = []
        from tests.conftest import bs_call_price
        for strike in [90, 95, 100, 105, 110]:
            price_30 = bs_call_price(100.0, strike, 30.0 / 365.0, 0.05, 0.20)
            price_60 = bs_call_price(100.0, strike, 60.0 / 365.0, 0.05, 0.22)
            points.append((strike, price_30, "Call", 30, exp_30))
            points.append((strike, price_60, "Call", 60, exp_60))

        df = pd.DataFrame(points, columns=["strike", "mid", "type", "TTE (days)", "expiration"])
        df["type"] = df["type"].astype("category")

        cfg = RiskConfig(n_steps=50, n_delta_grid=10, n_tte_grid=10,
                         iv_cache_enabled=True, iv_cache_ttl_minutes=999,
                         iv_cache_dir=str(tmp_path))

        cache_key = "cache_test"
        d1, t1, v1 = iv_surface.build_iv_surface(
            df, S0=100.0, r=0.05, cfg=cfg, cache_key=cache_key
        )
        assert (tmp_path / f"{cache_key}.npz").exists()

        def _raise(*args, **kwargs):
            raise AssertionError("fillDFIVDelta should not run on cache hit")

        monkeypatch.setattr(option_calculations, "fillDFIVDelta", _raise)
        d2, t2, v2 = iv_surface.build_iv_surface(
            df, S0=100.0, r=0.05, cfg=cfg, cache_key=cache_key
        )
        assert np.allclose(d1, d2)
        assert np.allclose(t1, t2)
        assert np.allclose(v1, v2)
