"""Tests for portfolio module."""

import sys
import os
import numpy as np
trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))

import pytest
from unittest.mock import patch, MagicMock
from scipy.stats import norm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import portfolio
import pdf
from scenarios import Scenario


class TestBuildSingleSmoke:
    """Smoke tests for _build_single with mocked data."""

    def _make_gaussian_pdf(self, mean=0.0, std=0.05, n=500):
        """Create a Gaussian return PDF."""
        returns = np.linspace(mean - 4 * std, mean + 4 * std, n)
        p = norm.pdf(returns, loc=mean, scale=std)
        p = p / trapz(p, returns)
        return returns, p

    def _make_mock_iv_surface(self):
        """Create a mock IV surface (flat vol)."""
        delta_grid = np.linspace(-1, 1, 100)
        tte_grid = np.linspace(7, 365, 50)
        vol_surface = np.ones((50, 100)) * 0.20
        return delta_grid, tte_grid, vol_surface

    @patch("portfolio.stock_data_utils")
    @patch("portfolio.iv_surface")
    def test_single_stock_returns_expected_keys(self, mock_iv, mock_sdu):
        """analyze_portfolio should return dict with expected keys."""
        mock_sdu.fetch_stock_price.return_value = 150.0
        mock_sdu.fetch_options_data.return_value = MagicMock()
        mock_iv.build_iv_surface.return_value = self._make_mock_iv_surface()

        # Mock the pdf module's functions to avoid full pipeline
        with patch("portfolio.pdf") as mock_pdf:
            returns, pdf_vals = self._make_gaussian_pdf()
            mock_pdf.iv_surface_to_call_prices.return_value = (
                np.linspace(130, 170, 500),
                np.maximum(150 - np.linspace(130, 170, 500), 0),
            )
            mock_pdf.extract_pdf.return_value = (np.linspace(130, 170, 498), np.ones(498) / 498)
            mock_pdf.price_pdf_to_return_pdf.return_value = (returns, pdf_vals)
            mock_pdf.pdf_statistics.return_value = {
                "mean": 0.01, "std": 0.05, "skew": 0.0, "kurtosis": 3.0,
                "p1": -0.12, "p5": -0.08, "p25": -0.03, "p50": 0.01,
                "p75": 0.05, "p95": 0.10, "p99": 0.13,
                "VaR_95": 0.08, "VaR_99": 0.12, "CVaR_95": 0.10, "CVaR_99": 0.14,
            }
            mock_pdf.portfolio_pdf.return_value = (np.linspace(-1000, 1000, 500), pdf_vals)

            result = portfolio.analyze_portfolio(
                positions={"AAPL": 100},
                r=0.05,
                target_tte=30,
            )

        assert "prices" in result
        assert "iv_surfaces" in result
        assert "individual_pdfs" in result
        assert "portfolio_pdf" in result
        assert "statistics" in result

    @patch("portfolio.stock_data_utils")
    @patch("portfolio.iv_surface")
    def test_multi_stock_calls_portfolio_pdf(self, mock_iv, mock_sdu):
        """Multi-stock portfolio should call portfolio_pdf for convolution."""
        mock_sdu.fetch_stock_price.side_effect = [150.0, 200.0]
        mock_sdu.fetch_options_data.return_value = MagicMock()
        mock_iv.build_iv_surface.return_value = self._make_mock_iv_surface()

        with patch("portfolio.pdf") as mock_pdf:
            returns, pdf_vals = self._make_gaussian_pdf()
            mock_pdf.iv_surface_to_call_prices.return_value = (
                np.linspace(130, 170, 500),
                np.maximum(150 - np.linspace(130, 170, 500), 0),
            )
            mock_pdf.extract_pdf.return_value = (np.linspace(130, 170, 498), np.ones(498) / 498)
            mock_pdf.price_pdf_to_return_pdf.return_value = (returns, pdf_vals)
            mock_pdf.pdf_statistics.return_value = {
                "mean": 0.01, "std": 0.05, "skew": 0.0, "kurtosis": 3.0,
                "p1": -0.12, "p5": -0.08, "p25": -0.03, "p50": 0.01,
                "p75": 0.05, "p95": 0.10, "p99": 0.13,
                "VaR_95": 0.08, "VaR_99": 0.12, "CVaR_95": 0.10, "CVaR_99": 0.14,
            }
            mock_pdf.portfolio_pdf.return_value = (np.linspace(-5000, 5000, 500), pdf_vals)

            result = portfolio.analyze_portfolio(
                positions={"AAPL": 100, "AMZN": 50},
                r=0.05,
                target_tte=30,
            )

        # portfolio_pdf should have been called for multi-stock
        mock_pdf.portfolio_pdf.assert_called_once()


class TestScenarioAnalysis(TestBuildSingleSmoke):
    """Scenario analysis smoke test."""

    @patch("portfolio.stock_data_utils")
    @patch("portfolio.iv_surface")
    def test_analyze_scenarios_returns_base_and_scenario(self, mock_iv, mock_sdu):
        mock_sdu.fetch_stock_price.return_value = 100.0
        mock_sdu.fetch_options_data.return_value = MagicMock()
        mock_sdu.fetch_dividend_yield.return_value = 0.0
        mock_iv.build_iv_surface.return_value = self._make_mock_iv_surface()

        with patch("portfolio.pdf") as mock_pdf:
            returns, pdf_vals = self._make_gaussian_pdf()
            mock_pdf.iv_surface_to_call_prices.return_value = (
                np.linspace(90, 110, 500),
                np.maximum(100 - np.linspace(90, 110, 500), 0),
            )
            mock_pdf.extract_pdf.return_value = (np.linspace(90, 110, 498), np.ones(498) / 498)
            mock_pdf.price_pdf_to_return_pdf.return_value = (returns, pdf_vals)
            mock_pdf.pdf_statistics.return_value = {
                "mean": 0.0, "std": 0.1, "skew": 0.0, "kurtosis": 3.0,
                "p1": -0.1, "p5": -0.05, "p25": -0.01, "p50": 0.0,
                "p75": 0.01, "p95": 0.05, "p99": 0.1,
                "VaR_95": 0.05, "VaR_99": 0.1, "CVaR_95": 0.06, "CVaR_99": 0.11,
            }
            mock_pdf.portfolio_pdf.return_value = (np.linspace(-1000, 1000, 500), pdf_vals)

            result = portfolio.analyze_scenarios(
                positions={"AAPL": 100},
                r=0.05,
                target_tte=30,
                scenarios=[Scenario(name="down", spot_shock_pct=-0.1, vol_shift=0.02, rate_shift=0.01)],
            )

        assert "base" in result
        assert "down" in result
