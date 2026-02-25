"""Tests for pdf module."""

import sys
import os
import numpy as np
trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))

import pytest
from scipy.stats import norm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pdf
from tests.conftest import bs_call_price
from config import RiskConfig


class TestExtractPDF:
    """Test Breeden-Litzenberger PDF extraction."""

    def _generate_bs_call_prices(self, S0, r, T, sigma, num_strikes=500):
        """Generate synthetic BS call prices on a uniform strike grid."""
        # Symmetrize around forward price
        F = S0 * np.exp(r * T)
        half_range = 3 * sigma * np.sqrt(T) * S0
        k_min = F - half_range
        k_max = F + half_range
        strikes = np.linspace(max(k_min, 1.0), k_max, num_strikes)
        call_prices = np.array([
            bs_call_price(S0, K, T, r, sigma) for K in strikes
        ])
        return strikes, call_prices

    def test_pdf_nonnegative(self):
        """Extracted PDF should be non-negative everywhere."""
        strikes, call_prices = self._generate_bs_call_prices(
            S0=100, r=0.05, T=0.25, sigma=0.20
        )
        s, p = pdf.extract_pdf(strikes, call_prices, r=0.05, tte=91.25)
        assert np.all(p >= 0), f"Negative PDF values found: min={p.min()}"

    def test_pdf_integrates_to_one(self):
        """Extracted PDF should integrate to ~1.0."""
        strikes, call_prices = self._generate_bs_call_prices(
            S0=100, r=0.05, T=0.25, sigma=0.20
        )
        s, p = pdf.extract_pdf(strikes, call_prices, r=0.05, tte=91.25)
        integral = trapz(p, s)
        assert abs(integral - 1.0) < 0.05, f"PDF integral = {integral}"

    def test_pdf_mode_near_forward(self):
        """PDF peak should be near the forward price for low vol."""
        S0, r, T, sigma = 100, 0.05, 0.25, 0.15
        strikes, call_prices = self._generate_bs_call_prices(S0, r, T, sigma)
        s, p = pdf.extract_pdf(strikes, call_prices, r=r, tte=T * 365)
        mode_strike = s[np.argmax(p)]
        forward = S0 * np.exp(r * T)
        # Mode of lognormal is exp(mu - sigma^2), should be close to forward
        assert abs(mode_strike - forward) < 10.0, (
            f"Mode at {mode_strike:.1f}, forward at {forward:.1f}"
        )


class TestPriceToReturnPDF:
    """Test price-space to return-space conversion."""

    def test_return_pdf_integrates_to_one(self):
        """Return-space PDF should integrate to ~1.0."""
        # Create a simple triangular PDF in price space
        strikes = np.linspace(80, 120, 500)
        p = np.maximum(1 - np.abs(strikes - 100) / 20, 0)
        p = p / trapz(p, strikes)

        returns, pdf_ret = pdf.price_pdf_to_return_pdf(strikes, p, S0=100)
        integral = trapz(pdf_ret, returns)
        assert abs(integral - 1.0) < 0.02, f"Return PDF integral = {integral}"

    def test_return_space_centered_near_zero(self):
        """Return PDF mean should be near 0 for ATM symmetric PDF."""
        strikes = np.linspace(80, 120, 500)
        p = np.maximum(1 - np.abs(strikes - 100) / 20, 0)
        p = p / trapz(p, strikes)

        returns, pdf_ret = pdf.price_pdf_to_return_pdf(strikes, p, S0=100)
        mean = trapz(returns * pdf_ret, returns)
        assert abs(mean) < 0.05, f"Return PDF mean = {mean}"


class TestPhysicalMeasure:
    """Test physical-measure PDF adjustment."""

    def test_adjust_pdf_physical_targets_mean(self):
        returns = np.linspace(-0.2, 0.2, 500)
        p = norm.pdf(returns, loc=0.0, scale=0.05)
        p = p / trapz(p, returns)
        target = 0.02
        r_adj, p_adj = pdf.adjust_pdf_physical(returns, p, target)
        mean = trapz(r_adj * p_adj, r_adj)
        assert abs(mean - target) < 0.005

class TestPortfolioPDF:
    """Test portfolio PDF convolution."""

    def _make_simple_pdf(self, mean=0.0, std=0.05, n=500):
        """Create a Gaussian return PDF."""
        returns = np.linspace(mean - 4 * std, mean + 4 * std, n)
        p = norm.pdf(returns, loc=mean, scale=std)
        p = p / trapz(p, returns)
        return returns, p

    def test_portfolio_pdf_integrates_to_one(self):
        """Convolved portfolio PDF should integrate to ~1.0."""
        ret_a, pdf_a = self._make_simple_pdf(0.0, 0.05)
        ret_b, pdf_b = self._make_simple_pdf(0.0, 0.08)

        stock_pdfs = {"A": (ret_a, pdf_a), "B": (ret_b, pdf_b)}
        positions = {"A": 100, "B": 50}
        prices = {"A": 150.0, "B": 200.0}

        pnl, ppdf = pdf.portfolio_pdf(stock_pdfs, positions, prices)
        integral = trapz(ppdf, pnl)
        assert abs(integral - 1.0) < 0.05, f"Portfolio PDF integral = {integral}"

    def test_single_stock_portfolio(self):
        """Single-stock portfolio PDF should match scaled individual PDF."""
        ret, p = self._make_simple_pdf(0.01, 0.05)
        stock_pdfs = {"A": (ret, p)}
        positions = {"A": 100}
        prices = {"A": 150.0}

        pnl, ppdf = pdf.portfolio_pdf(stock_pdfs, positions, prices)
        integral = trapz(ppdf, pnl)
        assert abs(integral - 1.0) < 0.05

    def test_convolution_widens_distribution(self):
        """Adding a second stock should widen the P&L distribution."""
        ret_a, pdf_a = self._make_simple_pdf(0.0, 0.05)
        ret_b, pdf_b = self._make_simple_pdf(0.0, 0.05)

        # Single stock
        stock_pdfs_1 = {"A": (ret_a, pdf_a)}
        positions_1 = {"A": 100}
        prices_1 = {"A": 100.0}
        pnl_1, ppdf_1 = pdf.portfolio_pdf(stock_pdfs_1, positions_1, prices_1)
        std_1 = np.sqrt(trapz((pnl_1 - trapz(pnl_1 * ppdf_1, pnl_1))**2 * ppdf_1, pnl_1))

        # Two stocks (independent)
        stock_pdfs_2 = {"A": (ret_a, pdf_a), "B": (ret_b, pdf_b)}
        positions_2 = {"A": 100, "B": 100}
        prices_2 = {"A": 100.0, "B": 100.0}
        pnl_2, ppdf_2 = pdf.portfolio_pdf(stock_pdfs_2, positions_2, prices_2)
        std_2 = np.sqrt(trapz((pnl_2 - trapz(pnl_2 * ppdf_2, pnl_2))**2 * ppdf_2, pnl_2))

        assert std_2 > std_1, f"Two-stock std {std_2} should be > single-stock std {std_1}"


class TestCopulaPDF:
    """Test Gaussian copula portfolio PDF."""

    def _make_simple_pdf(self, mean=0.0, std=0.05, n=500):
        """Create a Gaussian return PDF."""
        returns = np.linspace(mean - 4 * std, mean + 4 * std, n)
        p = norm.pdf(returns, loc=mean, scale=std)
        p = p / trapz(p, returns)
        return returns, p

    def test_copula_pdf_integrates_to_one(self):
        """Copula portfolio PDF should integrate to ~1.0."""
        ret_a, pdf_a = self._make_simple_pdf(0.0, 0.05)
        ret_b, pdf_b = self._make_simple_pdf(0.0, 0.08)

        stock_pdfs = {"A": (ret_a, pdf_a), "B": (ret_b, pdf_b)}
        positions = {"A": 100, "B": 50}
        prices = {"A": 150.0, "B": 200.0}
        corr = np.array([[1.0, 0.6], [0.6, 1.0]])

        cfg = RiskConfig(n_copula_samples=50_000, copula_seed=42)
        pnl, ppdf = pdf.portfolio_pdf(
            stock_pdfs, positions, prices,
            correlation_matrix=corr, cfg=cfg,
        )
        integral = trapz(ppdf, pnl)
        assert abs(integral - 1.0) < 0.05, f"Copula PDF integral = {integral}"

    def test_identity_corr_approx_convolution(self):
        """Identity correlation matrix should approximate convolution result."""
        ret_a, pdf_a = self._make_simple_pdf(0.0, 0.05, n=500)
        ret_b, pdf_b = self._make_simple_pdf(0.0, 0.05, n=500)

        stock_pdfs = {"A": (ret_a, pdf_a), "B": (ret_b, pdf_b)}
        positions = {"A": 100, "B": 100}
        prices = {"A": 100.0, "B": 100.0}

        # Convolution (independence)
        pnl_conv, ppdf_conv = pdf.portfolio_pdf(stock_pdfs, positions, prices)
        stats_conv = pdf.pdf_statistics(pnl_conv, ppdf_conv)

        # Copula with identity matrix (should match convolution)
        corr = np.eye(2)
        cfg = RiskConfig(n_copula_samples=200_000, copula_seed=42)
        pnl_cop, ppdf_cop = pdf.portfolio_pdf(
            stock_pdfs, positions, prices,
            correlation_matrix=corr, cfg=cfg,
        )
        stats_cop = pdf.pdf_statistics(pnl_cop, ppdf_cop)

        # Std should be similar (within 10%)
        assert abs(stats_conv["std"] - stats_cop["std"]) / stats_conv["std"] < 0.10, (
            f"std conv={stats_conv['std']:.2f} vs copula={stats_cop['std']:.2f}"
        )

    def test_positive_corr_widens_tails(self):
        """Positive correlation should produce wider tails than independence."""
        ret_a, pdf_a = self._make_simple_pdf(0.0, 0.05, n=500)
        ret_b, pdf_b = self._make_simple_pdf(0.0, 0.05, n=500)

        stock_pdfs = {"A": (ret_a, pdf_a), "B": (ret_b, pdf_b)}
        positions = {"A": 100, "B": 100}
        prices = {"A": 100.0, "B": 100.0}

        # Independence (convolution)
        pnl_ind, ppdf_ind = pdf.portfolio_pdf(stock_pdfs, positions, prices)
        stats_ind = pdf.pdf_statistics(pnl_ind, ppdf_ind)

        # High positive correlation
        corr = np.array([[1.0, 0.9], [0.9, 1.0]])
        cfg = RiskConfig(n_copula_samples=200_000, copula_seed=42)
        pnl_cor, ppdf_cor = pdf.portfolio_pdf(
            stock_pdfs, positions, prices,
            correlation_matrix=corr, cfg=cfg,
        )
        stats_cor = pdf.pdf_statistics(pnl_cor, ppdf_cor)

        # Correlated portfolio should have wider distribution
        assert stats_cor["std"] > stats_ind["std"], (
            f"Correlated std={stats_cor['std']:.2f} should be > independent std={stats_ind['std']:.2f}"
        )

    def test_reproducibility(self):
        """Same seed should produce identical results."""
        ret_a, pdf_a = self._make_simple_pdf(0.0, 0.05)
        ret_b, pdf_b = self._make_simple_pdf(0.0, 0.08)

        stock_pdfs = {"A": (ret_a, pdf_a), "B": (ret_b, pdf_b)}
        positions = {"A": 100, "B": 50}
        prices = {"A": 150.0, "B": 200.0}
        corr = np.array([[1.0, 0.5], [0.5, 1.0]])

        cfg = RiskConfig(n_copula_samples=10_000, copula_seed=123)
        pnl_1, ppdf_1 = pdf.portfolio_pdf(
            stock_pdfs, positions, prices,
            correlation_matrix=corr, cfg=cfg,
        )
        pnl_2, ppdf_2 = pdf.portfolio_pdf(
            stock_pdfs, positions, prices,
            correlation_matrix=corr, cfg=cfg,
        )
        np.testing.assert_array_almost_equal(pnl_1, pnl_2)
        np.testing.assert_array_almost_equal(ppdf_1, ppdf_2)

    def test_none_corr_uses_convolution(self):
        """correlation_matrix=None should fall back to convolution."""
        ret_a, pdf_a = self._make_simple_pdf(0.0, 0.05)
        ret_b, pdf_b = self._make_simple_pdf(0.0, 0.08)

        stock_pdfs = {"A": (ret_a, pdf_a), "B": (ret_b, pdf_b)}
        positions = {"A": 100, "B": 50}
        prices = {"A": 150.0, "B": 200.0}

        # Without correlation_matrix
        pnl_1, ppdf_1 = pdf.portfolio_pdf(stock_pdfs, positions, prices)

        # Explicitly None
        pnl_2, ppdf_2 = pdf.portfolio_pdf(
            stock_pdfs, positions, prices, correlation_matrix=None,
        )
        np.testing.assert_array_almost_equal(pnl_1, pnl_2)
        np.testing.assert_array_almost_equal(ppdf_1, ppdf_2)


class TestPDFStatistics:
    """Test pdf_statistics on known distributions."""

    def test_normal_mean(self, normal_pdf):
        """Standard normal should have mean near 0."""
        x, p = normal_pdf
        stats = pdf.pdf_statistics(x, p)
        assert abs(stats["mean"]) < 0.01, f"mean = {stats['mean']}"

    def test_normal_std(self, normal_pdf):
        """Standard normal should have std near 1."""
        x, p = normal_pdf
        stats = pdf.pdf_statistics(x, p)
        assert abs(stats["std"] - 1.0) < 0.02, f"std = {stats['std']}"

    def test_normal_skew(self, normal_pdf):
        """Standard normal should have skew near 0."""
        x, p = normal_pdf
        stats = pdf.pdf_statistics(x, p)
        assert abs(stats["skew"]) < 0.05, f"skew = {stats['skew']}"

    def test_normal_kurtosis(self, normal_pdf):
        """Standard normal should have raw kurtosis near 3."""
        x, p = normal_pdf
        stats = pdf.pdf_statistics(x, p)
        assert abs(stats["kurtosis"] - 3.0) < 0.1, f"kurtosis = {stats['kurtosis']}"

    def test_var_ordering(self, normal_pdf):
        """VaR_99 should be >= VaR_95."""
        x, p = normal_pdf
        stats = pdf.pdf_statistics(x, p)
        assert stats["VaR_99"] >= stats["VaR_95"], (
            f"VaR_99={stats['VaR_99']} < VaR_95={stats['VaR_95']}"
        )

    def test_cvar_ge_var(self, normal_pdf):
        """CVaR should be >= VaR at the same confidence level."""
        x, p = normal_pdf
        stats = pdf.pdf_statistics(x, p)
        assert stats["CVaR_95"] >= stats["VaR_95"] - 0.01, (
            f"CVaR_95={stats['CVaR_95']} < VaR_95={stats['VaR_95']}"
        )
        assert stats["CVaR_99"] >= stats["VaR_99"] - 0.01, (
            f"CVaR_99={stats['CVaR_99']} < VaR_99={stats['VaR_99']}"
        )

    def test_percentile_ordering(self, normal_pdf):
        """Percentiles should be monotonically increasing."""
        x, p = normal_pdf
        stats = pdf.pdf_statistics(x, p)
        pcts = [stats[f"p{l}"] for l in [1, 5, 25, 50, 75, 95, 99]]
        for i in range(len(pcts) - 1):
            assert pcts[i] <= pcts[i + 1], f"Percentiles not monotone: {pcts}"
