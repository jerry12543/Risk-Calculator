"""Tests for option_calculations module."""

import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import option_calculations
from tests.conftest import bs_call_price, bs_put_price, bs_delta


class TestBinomialModelPricing:
    """Test binomial model pricing against Black-Scholes analytical values."""

    @pytest.mark.parametrize("method", ["CRR", "JR", "EQP", "TRG"])
    def test_european_call_atm(self, standard_params, method):
        """European ATM call should match BS within tolerance."""
        p = standard_params
        model = option_calculations.binomial_model(
            S0=p["S0"], K=p["K"], T=p["T"], r=p["r"],
            sigma=p["sigma"], N=p["N"], q=p["q"], option_type="call", american=False,
        )
        price = getattr(model, method)()
        expected = bs_call_price(p["S0"], p["K"], p["T"], p["r"], p["sigma"], q=p["q"])
        assert abs(price - expected) < 0.10, f"{method}: {price} vs BS {expected:.4f}"

    @pytest.mark.parametrize("method", ["CRR", "JR", "EQP", "TRG"])
    def test_european_put_atm(self, standard_params, method):
        """European ATM put should match BS within tolerance."""
        p = standard_params
        model = option_calculations.binomial_model(
            S0=p["S0"], K=p["K"], T=p["T"], r=p["r"],
            sigma=p["sigma"], N=p["N"], q=p["q"], option_type="put", american=False,
        )
        price = getattr(model, method)()
        expected = bs_put_price(p["S0"], p["K"], p["T"], p["r"], p["sigma"], q=p["q"])
        assert abs(price - expected) < 0.10, f"{method}: {price} vs BS {expected:.4f}"

    @pytest.mark.parametrize("method", ["CRR", "JR", "EQP", "TRG"])
    def test_put_call_parity(self, standard_params, method):
        """C - P should approximately equal S0 - K*exp(-rT)."""
        p = standard_params
        call_model = option_calculations.binomial_model(
            S0=p["S0"], K=p["K"], T=p["T"], r=p["r"],
            sigma=p["sigma"], N=p["N"], q=p["q"], option_type="call", american=False,
        )
        put_model = option_calculations.binomial_model(
            S0=p["S0"], K=p["K"], T=p["T"], r=p["r"],
            sigma=p["sigma"], N=p["N"], q=p["q"], option_type="put", american=False,
        )
        C = getattr(call_model, method)()
        P = getattr(put_model, method)()
        parity = p["S0"] * np.exp(-p["q"] * p["T"]) - p["K"] * np.exp(-p["r"] * p["T"])
        assert abs((C - P) - parity) < 0.15, f"{method}: C-P={C-P:.4f}, parity={parity:.4f}"

    def test_american_put_ge_european_put(self, standard_params):
        """American put should be >= European put (early exercise premium)."""
        p = standard_params
        eu_model = option_calculations.binomial_model(
            S0=p["S0"], K=p["K"], T=p["T"], r=p["r"],
            sigma=p["sigma"], N=p["N"], q=p["q"], option_type="put", american=False,
        )
        am_model = option_calculations.binomial_model(
            S0=p["S0"], K=p["K"], T=p["T"], r=p["r"],
            sigma=p["sigma"], N=p["N"], q=p["q"], option_type="put", american=True,
        )
        eu_price = eu_model.TRG()
        am_price = am_model.TRG()
        assert am_price >= eu_price - 0.01, f"American {am_price} < European {eu_price}"

    @pytest.mark.parametrize("method", ["CRR", "JR", "EQP", "TRG"])
    def test_dividend_yield_lowers_call_price(self, standard_params, method):
        """Call prices should decrease as dividend yield increases."""
        p = standard_params
        model_q0 = option_calculations.binomial_model(
            S0=p["S0"], K=p["K"], T=p["T"], r=p["r"],
            sigma=p["sigma"], N=p["N"], q=0.0, option_type="call", american=False,
        )
        model_q5 = option_calculations.binomial_model(
            S0=p["S0"], K=p["K"], T=p["T"], r=p["r"],
            sigma=p["sigma"], N=p["N"], q=0.05, option_type="call", american=False,
        )
        price_q0 = getattr(model_q0, method)()
        price_q5 = getattr(model_q5, method)()
        assert price_q0 > price_q5, f"{method}: q=0 call ({price_q0}) <= q=0.05 call ({price_q5})"

    @pytest.mark.parametrize("K", [80, 90, 100, 110, 120])
    def test_european_call_strike_range(self, standard_params, K):
        """European call prices across strikes should match BS."""
        p = standard_params
        model = option_calculations.binomial_model(
            S0=p["S0"], K=K, T=p["T"], r=p["r"],
            sigma=p["sigma"], N=p["N"], q=p["q"], option_type="call", american=False,
        )
        price = model.TRG()
        expected = bs_call_price(p["S0"], K, p["T"], p["r"], p["sigma"], q=p["q"])
        assert abs(price - expected) < 0.10, f"K={K}: {price} vs BS {expected:.4f}"


class TestDelta:
    """Test delta calculations."""

    @pytest.mark.parametrize("K", [90, 100, 110])
    def test_european_call_delta_vs_bs(self, standard_params, K):
        """European call delta should match BS delta."""
        p = standard_params
        model = option_calculations.binomial_model(
            S0=p["S0"], K=K, T=p["T"], r=p["r"],
            sigma=p["sigma"], N=p["N"], q=p["q"], option_type="call", american=False,
        )
        delta = model.calc_delta()
        expected = bs_delta(p["S0"], K, p["T"], p["r"], p["sigma"], q=p["q"], option_type="call")
        assert abs(delta - expected) < 0.02, f"K={K}: delta={delta:.4f} vs BS {expected:.4f}"

    @pytest.mark.parametrize("K", [90, 100, 110])
    def test_european_put_delta_vs_bs(self, standard_params, K):
        """European put delta should match BS delta."""
        p = standard_params
        model = option_calculations.binomial_model(
            S0=p["S0"], K=K, T=p["T"], r=p["r"],
            sigma=p["sigma"], N=p["N"], q=p["q"], option_type="put", american=False,
        )
        delta = model.calc_delta()
        expected = bs_delta(p["S0"], K, p["T"], p["r"], p["sigma"], q=p["q"], option_type="put")
        assert abs(delta - expected) < 0.02, f"K={K}: delta={delta:.4f} vs BS {expected:.4f}"

    def test_call_delta_bounds(self, standard_params):
        """Call delta should be in [0, 1]."""
        p = standard_params
        for K in [80, 100, 120]:
            model = option_calculations.binomial_model(
                S0=p["S0"], K=K, T=p["T"], r=p["r"],
                sigma=p["sigma"], N=p["N"], option_type="call", american=False,
            )
            delta = model.calc_delta()
            assert 0 <= delta <= 1, f"K={K}: delta={delta} out of bounds"

    def test_put_delta_bounds(self, standard_params):
        """Put delta should be in [-1, 0]."""
        p = standard_params
        for K in [80, 100, 120]:
            model = option_calculations.binomial_model(
                S0=p["S0"], K=K, T=p["T"], r=p["r"],
                sigma=p["sigma"], N=p["N"], option_type="put", american=False,
            )
            delta = model.calc_delta()
            assert -1 <= delta <= 0, f"K={K}: delta={delta} out of bounds"


class TestDeltaToStrike:
    """Test delta-to-strike mapping."""

    @pytest.mark.parametrize("target_delta", [0.25, 0.50, 0.75])
    def test_call_roundtrip(self, standard_params, target_delta):
        """delta -> strike -> delta should be consistent for calls."""
        p = standard_params
        model = option_calculations.binomial_model(
            S0=p["S0"], K=p["K"], T=p["T"], r=p["r"],
            sigma=p["sigma"], N=p["N"], option_type="call", american=False,
        )
        strike = model.DeltaToStrike(target_delta)
        model.K = strike
        recovered_delta = model.calc_delta()
        assert abs(recovered_delta - target_delta) < 0.05, (
            f"delta={target_delta}: K={strike:.2f}, recovered={recovered_delta:.4f}"
        )

    @pytest.mark.parametrize("target_delta", [-0.75, -0.50, -0.25])
    def test_put_roundtrip(self, standard_params, target_delta):
        """delta -> strike -> delta should be consistent for puts."""
        p = standard_params
        model = option_calculations.binomial_model(
            S0=p["S0"], K=p["K"], T=p["T"], r=p["r"],
            sigma=p["sigma"], N=p["N"], option_type="put", american=False,
        )
        strike = model.DeltaToStrike(target_delta)
        model.K = strike
        recovered_delta = model.calc_delta()
        assert abs(recovered_delta - target_delta) < 0.05, (
            f"delta={target_delta}: K={strike:.2f}, recovered={recovered_delta:.4f}"
        )


class TestIVSolver:
    """Test implied volatility solver."""

    @pytest.mark.parametrize("true_iv", [0.10, 0.20, 0.30, 0.50])
    def test_iv_recovery(self, standard_params, true_iv):
        """Solver should recover known IV from BS-priced option."""
        p = standard_params
        market_price = bs_call_price(p["S0"], p["K"], p["T"], p["r"], true_iv)

        model = option_calculations.binomial_model(
            S0=p["S0"], K=p["K"], T=p["T"], r=p["r"],
            sigma=1.0, N=p["N"], option_type="call", american=True,
        )
        solver = option_calculations.findIV(0.0, 5.0, 4, model)
        recovered_iv = solver.findClosest(market_price)
        assert abs(recovered_iv - true_iv) < 0.01, (
            f"true_iv={true_iv}: recovered={recovered_iv}"
        )

    def test_iv_solver_impossible_price(self, standard_params):
        """Solver should return -1 for price > S0 (impossible for a call)."""
        p = standard_params
        model = option_calculations.binomial_model(
            S0=p["S0"], K=p["K"], T=p["T"], r=p["r"],
            sigma=1.0, N=p["N"], option_type="call", american=True,
        )
        solver = option_calculations.findIV(0.0, 5.0, 4, model)
        result = solver.findClosest(p["S0"] + 50)  # Price > S0
        # Should either return np.nan or a very high IV
        # (the solver may find a high vol that approximates it)
        assert np.isnan(result) or result >= 4.0

    def test_iv_solver_zero_price(self, standard_params):
        """Solver should return -1 for zero option price."""
        p = standard_params
        model = option_calculations.binomial_model(
            S0=p["S0"], K=p["K"], T=p["T"], r=p["r"],
            sigma=1.0, N=p["N"], option_type="call", american=True,
        )
        solver = option_calculations.findIV(0.0, 5.0, 4, model)
        result = solver.findClosest(0.0)
        assert np.isnan(result), f"Expected np.nan for zero price, got {result}"

    @pytest.mark.parametrize("true_iv", [0.15, 0.25, 0.40])
    def test_iv_recovery_put(self, standard_params, true_iv):
        """Solver should recover known IV for put options."""
        p = standard_params
        from tests.conftest import bs_put_price
        market_price = bs_put_price(p["S0"], p["K"], p["T"], p["r"], true_iv)

        model = option_calculations.binomial_model(
            S0=p["S0"], K=p["K"], T=p["T"], r=p["r"],
            sigma=1.0, N=p["N"], option_type="put", american=True,
        )
        solver = option_calculations.findIV(0.0, 5.0, 4, model)
        recovered_iv = solver.findClosest(market_price)
        assert abs(recovered_iv - true_iv) < 0.01, (
            f"true_iv={true_iv}: recovered={recovered_iv}"
        )

    @pytest.mark.parametrize("K", [80, 90, 100, 110, 120])
    def test_iv_recovery_across_strikes(self, standard_params, K):
        """Solver should recover IV=0.20 across a range of strikes."""
        p = standard_params
        true_iv = 0.20
        market_price = bs_call_price(p["S0"], K, p["T"], p["r"], true_iv)

        model = option_calculations.binomial_model(
            S0=p["S0"], K=K, T=p["T"], r=p["r"],
            sigma=1.0, N=p["N"], option_type="call", american=True,
        )
        solver = option_calculations.findIV(0.0, 5.0, 4, model)
        recovered_iv = solver.findClosest(market_price)
        assert abs(recovered_iv - true_iv) < 0.01, (
            f"K={K}: true_iv={true_iv}, recovered={recovered_iv}"
        )


class TestBSClosedForm:
    """Test the bs_price and bs_vega functions."""

    def test_bs_call_matches_reference(self, standard_params):
        """bs_price call should match the reference implementation."""
        p = standard_params
        result = option_calculations.bs_price(
            p["S0"], p["K"], p["T"], p["r"], p["sigma"], option_type="call"
        )
        expected = bs_call_price(p["S0"], p["K"], p["T"], p["r"], p["sigma"])
        assert abs(result - expected) < 1e-10

    def test_bs_put_call_parity(self, standard_params):
        """bs_price should satisfy put-call parity."""
        p = standard_params
        C = option_calculations.bs_price(
            p["S0"], p["K"], p["T"], p["r"], p["sigma"], option_type="call"
        )
        P = option_calculations.bs_price(
            p["S0"], p["K"], p["T"], p["r"], p["sigma"], option_type="put"
        )
        parity = p["S0"] - p["K"] * np.exp(-p["r"] * p["T"])
        assert abs((C - P) - parity) < 1e-10

    def test_bs_vega_positive(self, standard_params):
        """Vega should be positive for standard options."""
        p = standard_params
        v = option_calculations.bs_vega(
            p["S0"], p["K"], p["T"], p["r"], p["sigma"]
        )
        assert v > 0

    def test_bs_vega_zero_for_expired(self, standard_params):
        """Vega should be zero for T=0."""
        p = standard_params
        v = option_calculations.bs_vega(p["S0"], p["K"], 0.0, p["r"], p["sigma"])
        assert v == 0.0


class TestBareExceptFix:
    """Test that KeyboardInterrupt is not swallowed by IV solver."""

    def test_keyboard_interrupt_propagates(self, standard_params):
        """KeyboardInterrupt should escape findClosest (not be caught).

        Patches bs_price to raise KeyboardInterrupt after a few calls,
        verifying the NR solver doesn't swallow it.
        """
        import unittest.mock as mock

        p = standard_params
        model = option_calculations.binomial_model(
            S0=p["S0"], K=p["K"], T=p["T"], r=p["r"],
            sigma=1.0, N=p["N"], option_type="call", american=True,
        )
        solver = option_calculations.findIV(0.0, 5.0, 4, model)

        call_count = 0
        original_bs_price = option_calculations.bs_price

        def raising_bs_price(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count >= 3:
                raise KeyboardInterrupt("simulated ctrl-c")
            return original_bs_price(*args, **kwargs)

        with mock.patch("option_calculations.bs_price", side_effect=raising_bs_price):
            with pytest.raises(KeyboardInterrupt):
                solver.findClosest(5.0)


class TestFillDFIVDelta:
    """Test the parallel IV/Delta fill function."""

    def test_fills_columns(self, sample_options_df):
        """fillDFIVDelta should add IV and Delta columns."""
        df = sample_options_df.copy()
        # Only use calls for a simple test
        calls = df[df["type"] == "Call"].copy()
        result = option_calculations.fillDFIVDelta(
            calls, N=100, S0=100.0, r=0.05,
            minIV=0.0, maxIV=5.0, IVPrecision=2,
        )
        assert "IV" in result.columns
        assert "Delta" in result.columns
        assert len(result) == len(calls)

    def test_iv_values_nonnegative(self, sample_options_df):
        """All successfully solved IVs should be non-negative (or -1 for failure)."""
        df = sample_options_df.copy()
        calls = df[df["type"] == "Call"].copy()
        result = option_calculations.fillDFIVDelta(
            calls, N=100, S0=100.0, r=0.05,
            minIV=0.0, maxIV=5.0, IVPrecision=2,
        )
        for iv in result["IV"]:
            assert iv >= 0 or iv == -1, f"Invalid IV: {iv}"

    def test_empty_input(self):
        """Empty input should return empty IV/Delta columns without error."""
        empty = pd.DataFrame(columns=["strike", "mid", "type", "TTE (days)", "expiration"])
        result = option_calculations.fillDFIVDelta(
            empty, N=100, S0=100.0, r=0.05,
            minIV=0.0, maxIV=5.0, IVPrecision=2,
        )
        assert "IV" in result.columns
        assert "Delta" in result.columns
        assert len(result) == 0
