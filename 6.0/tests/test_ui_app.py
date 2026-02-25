"""Tests for Dash app callbacks."""

import os
import sys

from dash import html

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import ui.app as app_mod


def test_update_dashboard_shows_error_panel_on_backend_failure(monkeypatch):
    """Callback should render visible content when backend analysis fails."""
    def _raise(**kwargs):
        raise ValueError("backend unavailable")

    monkeypatch.setattr(app_mod, "analyze_portfolio", _raise)

    content, metrics, timing, _ = app_mod.update_dashboard(
        1,
        "tab-pdf",
        [{"Symbol": "AAPL", "Quantity": 100}],
        30,
        [],
    )

    assert isinstance(content, html.Div)
    assert content.children
    assert isinstance(metrics, html.Div)
    assert isinstance(timing, html.Div)
