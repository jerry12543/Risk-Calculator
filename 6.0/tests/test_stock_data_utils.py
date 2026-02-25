"""Tests for stock_data_utils module."""

import sys
import os
import pandas as pd
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import stock_data_utils


class TestCleanOptionsData:
    """Test options data cleaning."""

    def test_mid_price_computed(self, sample_raw_options_df):
        """clean_options_data should compute mid = (bid + ask) / 2."""
        result = stock_data_utils.clean_options_data(sample_raw_options_df.copy())
        
        # Determine expected mid calculation only on the rows that survive the filter
        # The filter checks spread <= 0.50 * mid
        expected_mid = (sample_raw_options_df["bid"] + sample_raw_options_df["ask"]) / 2
        spread = sample_raw_options_df["ask"] - sample_raw_options_df["bid"]
        valid_mask = (spread / expected_mid) <= 0.50
        
        expected_mid_filtered = expected_mid[valid_mask].reset_index(drop=True)
        
        np.testing.assert_array_almost_equal(
            result["mid"].values, np.round(expected_mid_filtered.values, 2), decimal=2
        )

    def test_tte_computed(self, sample_raw_options_df):
        """clean_options_data should compute TTE in days."""
        result = stock_data_utils.clean_options_data(sample_raw_options_df.copy())
        assert "TTE (days)" in result.columns
        assert all(result["TTE (days)"] > 0)

    def test_columns_selected(self, sample_raw_options_df):
        """Output should have exactly the expected columns."""
        result = stock_data_utils.clean_options_data(sample_raw_options_df.copy())
        expected_cols = {"strike", "mid", "type", "TTE (days)", "expiration"}
        assert set(result.columns) == expected_cols

    def test_expired_options_removed(self):
        """Options with TTE <= 0 should be removed."""
        today = pd.Timestamp.today().normalize()
        yesterday = (today - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        tomorrow = (today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

        data = {
            "strike": [100.0, 100.0],
            "bid": [5.0, 5.0],
            "ask": [6.0, 6.0],
            "type": pd.Categorical(["Call", "Call"], categories=["Call", "Put"]),
            "expiration": [yesterday, tomorrow],
        }
        df = pd.DataFrame(data)
        result = stock_data_utils.clean_options_data(df)
        assert len(result) == 1
        assert result.iloc[0]["TTE (days)"] > 0

    def test_volume_filtering(self):
        """Options with < 10 volume should be filtered out."""
        today = pd.Timestamp.today().normalize()
        exp = (today + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        data = {
            "strike": [100.0, 105.0],
            "bid": [5.0, 3.0],
            "ask": [6.0, 4.0],
            "volume": [15, 5],
            "type": pd.Categorical(["Call", "Call"], categories=["Call", "Put"]),
            "expiration": [exp, exp],
        }
        df = pd.DataFrame(data)
        result = stock_data_utils.clean_options_data(df)
        assert len(result) == 1
        assert result.iloc[0]["strike"] == 100.0

    def test_open_interest_filtering(self):
        """Options with < 100 open interest should be filtered out."""
        today = pd.Timestamp.today().normalize()
        exp = (today + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        data = {
            "strike": [100.0, 105.0],
            "bid": [5.0, 3.0],
            "ask": [6.0, 4.0],
            "openInterest": [150, 50],
            "type": pd.Categorical(["Call", "Call"], categories=["Call", "Put"]),
            "expiration": [exp, exp],
        }
        df = pd.DataFrame(data)
        result = stock_data_utils.clean_options_data(df)
        assert len(result) == 1
        assert result.iloc[0]["strike"] == 100.0

    def test_spread_filtering(self):
        """Options with spread > 50% of mid should be filtered out."""
        today = pd.Timestamp.today().normalize()
        exp = (today + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        data = {
            "strike": [100.0, 105.0],
            "bid": [5.0, 2.0],  # Mid: 5.5, spread: 1.0 (18%) vs Mid: 4.0, spread: 4.0 (100%)
            "ask": [6.0, 6.0],
            "type": pd.Categorical(["Call", "Call"], categories=["Call", "Put"]),
            "expiration": [exp, exp],
        }
        df = pd.DataFrame(data)
        result = stock_data_utils.clean_options_data(df)
        assert len(result) == 1
        assert result.iloc[0]["strike"] == 100.0

    def test_zero_bid_filtering(self):
        """Options with zero bid should be filtered out."""
        today = pd.Timestamp.today().normalize()
        exp = (today + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        data = {
            "strike": [100.0, 105.0],
            "bid": [5.0, 0.0],
            "ask": [6.0, 2.0],
            "type": pd.Categorical(["Call", "Call"], categories=["Call", "Put"]),
            "expiration": [exp, exp],
        }
        df = pd.DataFrame(data)
        result = stock_data_utils.clean_options_data(df)
        assert len(result) == 1
        assert result.iloc[0]["strike"] == 100.0

    def test_liquidity_fallback_for_large_sparse_chain(self):
        """Large chains should relax volume/OI filters when strict pass is too sparse."""
        today = pd.Timestamp.today().normalize()
        exp_30 = (today + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        exp_60 = (today + pd.Timedelta(days=60)).strftime("%Y-%m-%d")

        n = 60
        strikes = np.linspace(80, 140, n)
        bids = np.linspace(1.0, 6.0, n)
        asks = bids + 0.4  # Spread ratio below 50% across rows

        df = pd.DataFrame(
            {
                "strike": strikes,
                "bid": bids,
                "ask": asks,
                "volume": np.full(n, 1),        # Would fail strict volume >= 10
                "openInterest": np.full(n, 0),  # Would fail strict OI >= 100
                "type": pd.Categorical(["Call"] * n, categories=["Call", "Put"]),
                "expiration": [exp_30] * (n // 2) + [exp_60] * (n - n // 2),
            }
        )

        result = stock_data_utils.clean_options_data(df)
        assert len(result) == n
        assert result["TTE (days)"].nunique() == 2


class TestParquetRoundTrip:
    """Test parquet save/load round-trip."""

    def test_save_and_load(self, tmp_path, sample_raw_options_df):
        """Data should survive parquet round-trip."""
        # Temporarily override data dir
        original_data_dir = "data"
        data_dir = str(tmp_path / "data")
        os.makedirs(data_dir, exist_ok=True)

        symbol = "TEST"
        last_price = 150.25
        path = f"{data_dir}/{symbol}.parquet"
        temp_path = f"{data_dir}/.tmp_{symbol}.parquet"

        import pyarrow.parquet as pq
        import pyarrow as pa

        metadata = {
            b"last_price": str(last_price).encode("utf-8"),
            b"symbol": symbol.encode("utf-8"),
            b"saved_at": pd.Timestamp.now().isoformat().encode("utf-8"),
            b"schema_version": b"1.1",
        }
        table = pa.Table.from_pandas(sample_raw_options_df)
        table = table.replace_schema_metadata(metadata)
        pq.write_table(table, path, compression="zstd")

        # Read back
        loaded = pd.read_parquet(path)
        assert len(loaded) == len(sample_raw_options_df)
        np.testing.assert_array_almost_equal(
            loaded["strike"].values, sample_raw_options_df["strike"].values
        )

        # Check metadata
        meta = pq.read_metadata(path).metadata
        assert float(meta[b"last_price"].decode()) == last_price
        assert meta[b"symbol"].decode() == symbol


class TestSymbolValidation:
    """Test symbol validation."""

    def test_valid_symbols(self):
        """Standard ticker symbols should be accepted."""
        for sym in ["AAPL", "A", "MSFT", "GOOGL"]:
            result = stock_data_utils.validate_symbol(sym)
            assert result == sym

    def test_class_shares(self):
        """Class share tickers (BRK.B) should be accepted."""
        result = stock_data_utils.validate_symbol("BRK.B")
        assert result == "BRK.B"

    def test_lowercase_uppercased(self):
        """Lowercase input should be auto-uppercased."""
        result = stock_data_utils.validate_symbol("aapl")
        assert result == "AAPL"

    def test_path_traversal_rejected(self):
        """Path traversal attempts should raise ValueError."""
        with pytest.raises(ValueError):
            stock_data_utils.validate_symbol("../../etc/passwd")

    def test_empty_rejected(self):
        """Empty string should raise ValueError."""
        with pytest.raises(ValueError):
            stock_data_utils.validate_symbol("")

    def test_numeric_rejected(self):
        """Numeric-only strings should raise ValueError."""
        with pytest.raises(ValueError):
            stock_data_utils.validate_symbol("12345")

    def test_overlong_rejected(self):
        """Strings longer than 5 chars should raise ValueError."""
        with pytest.raises(ValueError):
            stock_data_utils.validate_symbol("TOOLONG")

    def test_special_chars_rejected(self):
        """Strings with special characters should raise ValueError."""
        for sym in ["AA/BB", "A B", "A;B", "A\nB"]:
            with pytest.raises(ValueError):
                stock_data_utils.validate_symbol(sym)


class TestDividendYield:
    """Test dividend yield sourcing."""

    def test_dividend_yield_from_info(self, monkeypatch):
        class DummyTicker:
            def get_info(self):
                return {"dividendYield": 0.015}

            @property
            def dividends(self):
                return pd.Series(dtype=float)

        monkeypatch.setattr(stock_data_utils.yf, "Ticker", lambda symbol: DummyTicker())
        y = stock_data_utils.fetch_dividend_yield("AAPL", price=100.0)
        assert abs(y - 0.015) < 1e-9

    def test_dividend_yield_from_trailing_dividends(self, monkeypatch):
        class DummyTicker:
            def get_info(self):
                return {}

            @property
            def dividends(self):
                idx = pd.date_range(end=pd.Timestamp.now(), periods=4, freq="90D")
                return pd.Series([0.5, 0.5, 0.5, 0.5], index=idx)

        monkeypatch.setattr(stock_data_utils.yf, "Ticker", lambda symbol: DummyTicker())
        y = stock_data_utils.fetch_dividend_yield("AAPL", price=100.0)
        assert abs(y - 0.02) < 1e-9


class TestCorrelationMatrix:
    """Test correlation estimation resiliency."""

    def test_estimate_correlation_handles_fetch_failures(self, monkeypatch):
        """History fetch failures should degrade to identity matrix."""
        class BadTicker:
            def __init__(self, symbol):
                self.symbol = symbol

            def history(self, period="1y", interval="1d"):
                raise RuntimeError("network down")

        monkeypatch.setattr(stock_data_utils.yf, "Ticker", BadTicker)
        corr = stock_data_utils.estimate_correlation_matrix(["AAPL", "MSFT"])
        np.testing.assert_allclose(corr, np.eye(2))


class TestCacheStaleness:
    """Test parquet cache expiration via saved_at metadata."""

    def test_cache_expiration(self, sample_raw_options_df, tmp_path, monkeypatch):
        """_retrieve_local_data should raise FileNotFoundError if cache is expired."""
        symbol = "TTT"
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(stock_data_utils, "DATA_DIR", data_dir)
        path = data_dir / f"{symbol}.parquet"

        import pyarrow.parquet as pq
        import pyarrow as pa
        from config import RiskConfig

        # Save with an old timestamp (120 mins ago)
        old_time = pd.Timestamp.now() - pd.Timedelta(minutes=120)
        metadata = {
            b"last_price": b"150.25",
            b"symbol": symbol.encode("utf-8"),
            b"saved_at": old_time.isoformat().encode("utf-8"),
            b"schema_version": b"1.1",
        }
        table = pa.Table.from_pandas(sample_raw_options_df)
        table = table.replace_schema_metadata(metadata)
        pq.write_table(table, str(path), compression="zstd")

        # Expected TTL is 60 mins
        cfg = RiskConfig(cache_ttl_minutes=60)

        with pytest.raises(FileNotFoundError, match="not found in local storage"):
            stock_data_utils._retrieve_local_data(symbol, "options_data", force=False, cfg=cfg)

        # Update metadata to be recent (10 mins ago)
        recent_time = pd.Timestamp.now() - pd.Timedelta(minutes=10)
        metadata[b"saved_at"] = recent_time.isoformat().encode("utf-8")
        table = table.replace_schema_metadata(metadata)
        pq.write_table(table, str(path), compression="zstd")

        # Should not raise exception anymore
        result = stock_data_utils._retrieve_local_data(symbol, "options_data", force=False, cfg=cfg)
        assert len(result) == len(sample_raw_options_df)

        # Cleanup
        if path.exists():
            path.unlink()
