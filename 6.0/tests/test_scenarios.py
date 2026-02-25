"""Tests for scenario utilities."""

import numpy as np

from scenarios import Scenario, apply_scenario, shift_yield_curve


def test_apply_scenario_spot_and_vol():
    prices = {"AAPL": 100.0}
    iv_surfaces = {"AAPL": (np.array([-1, 0, 1]), np.array([30, 60]), np.array([[0.2, 0.2, 0.2],[0.3, 0.3, 0.3]]))}
    scn = Scenario(name="shock", spot_shock_pct=-0.1, vol_shift=0.05)
    p2, s2 = apply_scenario(prices, iv_surfaces, scn)
    assert abs(p2["AAPL"] - 90.0) < 1e-9
    assert np.allclose(s2["AAPL"][2], np.array([[0.25, 0.25, 0.25],[0.35, 0.35, 0.35]]))


def test_shift_yield_curve():
    curve = [(30, 0.03), (365, 0.05)]
    shifted = shift_yield_curve(curve, 0.01)
    assert shifted[0] == (30.0, 0.04)
    assert abs(shifted[1][1] - 0.06) < 1e-12
