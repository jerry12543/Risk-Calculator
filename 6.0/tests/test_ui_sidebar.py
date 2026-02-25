"""Tests for UI sidebar helpers."""

import os
import sys

from dash import html

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ui.components.sidebar import render_timing_panel


def test_render_timing_panel_accepts_nested_timing_dict():
    """Nested timing payloads from backend should render without crashing."""
    timing = {
        "single_symbol_s": {"AAPL": 0.125},
        "per_symbol": {
            "AAPL": {"fetch_s": 0.042, "iv_surface_s": 0.055},
            "MSFT": {"fetch_s": 0.038, "iv_surface_s": 0.060},
        },
        "portfolio_slices_s": 0.410,
        "total_s": 0.980,
    }

    panel = render_timing_panel(timing)
    assert isinstance(panel, html.Div)
    assert len(panel.children) == 7
