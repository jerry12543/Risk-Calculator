"""Tests for yield curve utilities."""

import pytest

from rates import rate_for_tte


def test_rate_interpolation():
    curve = {30: 0.03, 365: 0.05}
    assert rate_for_tte(30, 0.0, curve) == 0.03
    assert rate_for_tte(365, 0.0, curve) == 0.05
    mid = rate_for_tte(197.5, 0.0, curve)
    assert abs(mid - 0.04) < 1e-9


def test_rate_extrapolation_flat():
    curve = [(30, 0.03), (365, 0.05)]
    assert rate_for_tte(10, 0.0, curve) == 0.03
    assert rate_for_tte(500, 0.0, curve) == 0.05


def test_invalid_curve():
    with pytest.raises(ValueError):
        rate_for_tte(30, 0.0, [])
