"""Tests for iv_surface module."""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import iv_surface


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

    @pytest.mark.xfail(reason="v5 bug: remove_outliers crashes on empty input")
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
