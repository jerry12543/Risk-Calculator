"""Utility functions for fetching and processing stock data from Yahoo Finance."""

import re
import numpy as np
import yfinance as yf
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
import logging
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import requests
import pyarrow.parquet as pq
import pyarrow as pa
from pathlib import Path

from config import RiskConfig, DEFAULT_CONFIG


logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

DATA_DIR = (Path(__file__).resolve().parent / "data")

_SYMBOL_PATTERN = re.compile(r'^[A-Z]{1,5}(\.[A-Z]{1,2})?$')


def validate_symbol(symbol: str) -> str:
    """Validate and normalize a ticker symbol.

    Accepts 1-5 uppercase letters, optionally followed by a dot and 1-2
    uppercase letters (e.g., BRK.B). Input is auto-uppercased.

    Raises:
        ValueError: If the symbol is invalid.
    """
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError(f"Invalid ticker symbol: {symbol!r}")
    symbol = symbol.strip().upper()
    if not _SYMBOL_PATTERN.match(symbol):
        raise ValueError(
            f"Invalid ticker symbol: {symbol!r}. "
            "Must be 1-5 uppercase letters, optionally followed by .XX"
        )
    return symbol


def save_data(symbol, options_df, last_price):
    """Atomic write with transaction-like safety."""
    symbol = validate_symbol(symbol)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{symbol}.parquet"
    temp_path = DATA_DIR / f".tmp_{symbol}.parquet"

    metadata = {
        b"last_price": str(last_price).encode("utf-8"),
        b"symbol": symbol.encode("utf-8"),
        b"saved_at": pd.Timestamp.now().isoformat().encode("utf-8"),
        b"schema_version": b"1.1",
    }

    try:
        table = pa.Table.from_pandas(options_df)
        table = table.replace_schema_metadata(metadata)
        pq.write_table(table, str(temp_path), compression='zstd')
        Path(temp_path).rename(path)
    except Exception as e:
        logger.error(f"Save failed for {symbol}: {str(e)}")
        if Path(temp_path).exists():
            Path(temp_path).unlink()
        raise


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((requests.exceptions.RequestException, KeyError)),
)
def safe_fetch_option_chain(ticker, date):
    return ticker.option_chain(date)


def _retrieve_local_data(symbol: str, data_type: str, force: bool, cfg: RiskConfig | None = None) -> pd.DataFrame:
    """Retrieve local data stored in parquet file."""
    symbol = validate_symbol(symbol)
    logger.debug(f"[_retrieve_local_data] Attempting to retrieve {data_type} for {symbol} (force={force})...")
    if force:
        logger.warning("[_retrieve_local_data] Force scrape triggered. Data will not be retrieved locally.")
        raise FileNotFoundError("forcing scrape")
    try:
        if cfg is None:
            cfg = DEFAULT_CONFIG

        path = DATA_DIR / f"{symbol}.parquet"
        metadata = pq.read_metadata(str(path)).metadata
        
        saved_at_str = metadata.get(b"saved_at")
        if saved_at_str:
            saved_at = pd.Timestamp(saved_at_str.decode("utf-8"))
            if pd.Timestamp.now() - saved_at > pd.Timedelta(minutes=cfg.cache_ttl_minutes):
                logger.warning(f"[_retrieve_local_data] Cache expired for {symbol}. Age > {cfg.cache_ttl_minutes} mins.")
                raise FileNotFoundError("cache expired")

        if data_type == "last_price":
            raw = metadata[b"last_price"]
            return pd.DataFrame({"last_price": [float(raw.decode("utf-8"))]})
        df = pd.read_parquet(str(path))
        return df
    except (FileNotFoundError, KeyError):
        logger.error(f"[_retrieve_local_data] {data_type} not found in local storage for {symbol}. Raising exception.")
        raise FileNotFoundError(f"{data_type} not found in local storage for {symbol}")


def _fetch_with_fallback(symbol: str, data_type: str, force: bool, process_func=None, cfg: RiskConfig | None = None) -> pd.DataFrame:
    """
    Fetch data, falling back to scrape if local data is unavailable.

    Args:
        symbol: Stock ticker symbol.
        data_type: Type of data to fetch (e.g., "options_data" or "last_price").
        force: Force a scrape if True.
        process_func: Function to process the retrieved data.

    Returns:
        Retrieved or processed data.
    """
    max_retries = 3
    logger.info(f"[_fetch_with_fallback] Fetching {data_type} for {symbol} (force={force})...")
    for attempt in range(max_retries):
        try:
            data = _retrieve_local_data(symbol, data_type, force, cfg=cfg)
            if process_func:
                logger.debug(f"[_fetch_with_fallback] Processing {data_type} for {symbol} using {process_func.__name__}.")
                data = process_func(data)
            return data
        except (FileNotFoundError, KeyError):
            logger.warning(f"[_fetch_with_fallback] {data_type} not found locally for {symbol}. Scraping data.")
            try:
                scrape_stock_data(symbol)
            except Exception as e:
                logger.error(f"Scrape failed (attempt {attempt+1}/{max_retries}): {str(e)}")
                continue
            force = False
    raise RuntimeError(f"[_fetch_with_fallback] Max retries exceeded for {symbol}.")


def fetch_options_data(symbol: str, process: bool = False, force: bool = False, cfg: RiskConfig | None = None) -> pd.DataFrame:
    """
    Fetch options data for the given symbol.

    Args:
        symbol: Stock ticker symbol.
        process: Whether to clean the data (mid price, TTE).
        force: Whether to force a scrape.

    Returns:
        Options data DataFrame.
    """
    symbol = validate_symbol(symbol)
    logger.info(f"[fetch_options_data] Starting fetch for {symbol} (process={process}, force={force}).")
    return _fetch_with_fallback(symbol, 'options_data', force, clean_options_data if process else None, cfg=cfg)


def fetch_stock_price(symbol: str, force: bool = False, cfg: RiskConfig | None = None) -> float:
    """
    Fetch the latest stock price for the given symbol.

    Args:
        symbol: Stock ticker symbol.
        force: Whether to force a scrape.

    Returns:
        Latest stock price.
    """
    symbol = validate_symbol(symbol)
    logger.info(f"[fetch_stock_price] Fetching stock price for {symbol} (force={force})...")
    price = _fetch_with_fallback(symbol, 'last_price', force, cfg=cfg)["last_price"].iloc[0]
    logger.info(f"[fetch_stock_price] Retrieved stock price for {symbol}: {price}")
    return price


def fetch_dividend_yield(
    symbol: str,
    price: float | None = None,
    force: bool = False,
    cfg: RiskConfig | None = None,
) -> float:
    """Fetch trailing dividend yield for a symbol.

    Attempts to use Yahoo Finance info fields first, then falls back to
    trailing 12-month dividends divided by the current price.
    """
    symbol = validate_symbol(symbol)
    if price is None:
        try:
            price = fetch_stock_price(symbol, force=force, cfg=cfg)
        except Exception:
            price = None

    ticker = yf.Ticker(symbol)
    try:
        info = ticker.get_info()
        for key in ("dividendYield", "trailingAnnualDividendYield"):
            val = info.get(key)
            if val is not None:
                return float(val)
    except Exception:
        pass

    try:
        divs = ticker.dividends
        if divs is None or len(divs) == 0 or price is None or price <= 0:
            return 0.0
        cutoff = pd.Timestamp.now(tz=divs.index.tz) - pd.Timedelta(days=365)
        trailing = divs[divs.index >= cutoff].sum()
        if trailing <= 0:
            return 0.0
        return float(trailing / price)
    except Exception:
        return 0.0


def scrape_stock_data(symbol: str, process: bool = False) -> None:
    """
    Scrape data from Yahoo Finance for the given symbol.

    Args:
        symbol: Stock ticker symbol.
        process: Whether to process the options data.
    """
    symbol = validate_symbol(symbol)
    logger.info(f"[scrape_stock_data] Scraping data for symbol: {symbol}...")
    ticker = yf.Ticker(symbol)
    try:
        last_price = round(ticker.fast_info['last_price'], 2)
        expirations = ticker.options
    except KeyError:
        logger.info(f"[scrape_stock_data] Failed to retrieve data for symbol: {symbol}. Check if the symbol is valid or if Yahoo Finance is accessible.", exc_info=True)
        raise ValueError(f"Failed to retrieve data for symbol: {symbol}")

    def _fetch_and_process(date):
        chain = safe_fetch_option_chain(ticker, date)
        return process_option_chain_data(chain, date)

    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(_fetch_and_process, date) for date in expirations]
        logger.info(f"[scrape_stock_data] Submitted {len(futures)} expiration dates.")

        data_frames = []
        for future in futures:
            try:
                data_frames.append(future.result())
            except Exception as e:
                logger.error(f"[scrape_stock_data] Failed to retrieve data for symbol: {symbol}.", exc_info=True)
                continue

    options_data = pd.concat(data_frames, ignore_index=True)

    if process:
        logger.info("[scrape_stock_data] Processing scraped options data.")
        options_data = clean_options_data(options_data)

    save_data(symbol, options_data, last_price)
    logger.info(f"[scrape_stock_data] Data for {symbol} scraped and saved successfully.")


def process_option_chain_data(option_chain, expiration_date: str) -> pd.DataFrame:
    """
    Combine call and put options into a single DataFrame with expiration date.

    Args:
        option_chain: The option chain for a given expiration date.
        expiration_date: The expiration date string.

    Returns:
        Combined DataFrame of calls and puts.
    """
    logger.debug(f"[process_option_chain_data] Processing options chain for expiration date: {expiration_date}...")
    calls, puts = option_chain.calls, option_chain.puts
    calls['type'], puts['type'] = 'Call', 'Put'
    opts = pd.concat([calls, puts], ignore_index=True)
    opts['expiration'] = expiration_date
    opts['type'] = opts['type'].astype('category')
    return opts


def clean_options_data(options_data: pd.DataFrame) -> pd.DataFrame:
    """
    Process raw options data into a cleaned DataFrame with liquidity filtering.

    Args:
        options_data: Raw options data.

    Returns:
        Cleaned DataFrame with columns: strike, mid, type, TTE (days), expiration.
    """
    logger.info("[clean_options_data] Cleaning and preparing options data.")
    
    # 1. Base calculations
    # Use full precision for mid; rounding to 2 decimals collapses many OTM prices to 0.00
    options_data['mid'] = (options_data['bid'] + options_data['ask']) / 2
    today = pd.Timestamp.today().normalize()
    options_data['TTE (days)'] = (pd.to_datetime(options_data['expiration']).dt.normalize() - today).dt.days

    # 2. Drop basic invalid rows
    options_data = options_data.dropna(subset=['mid', 'strike', 'type', 'expiration', 'bid', 'ask'])
    options_data = options_data[(options_data['TTE (days)'] > 0) & (options_data['mid'] > 0) & (options_data['strike'] > 0)]

    # 3. Liquidity filtering (P1 Roadmap Items), with guarded fallback.
    initial_count = len(options_data)
    base_options = options_data.copy()

    def _apply_liquidity_filters(
        df: pd.DataFrame,
        *,
        spread_limit: float | None = 0.50,
        min_volume: int | None = 10,
        min_open_interest: int | None = 100,
    ) -> pd.DataFrame:
        out = df[df["bid"] > 0]
        if spread_limit is not None:
            spread = out["ask"] - out["bid"]
            spread_ratio = spread / out["mid"]
            out = out[spread_ratio <= spread_limit]
        if min_volume is not None and "volume" in out.columns:
            out = out.copy()
            out["volume"] = out["volume"].fillna(0)
            out = out[out["volume"] >= min_volume]
        if min_open_interest is not None and "openInterest" in out.columns:
            out = out.copy()
            out["openInterest"] = out["openInterest"].fillna(0)
            out = out[out["openInterest"] >= min_open_interest]
        return out

    options_data = _apply_liquidity_filters(base_options)

    # Older cache snapshots can have stale liquidity columns that wipe out nearly all rows.
    # For large chains only, relax non-price filters so downstream IV surface construction can proceed.
    min_rows_for_stability = max(10, int(initial_count * 0.08))
    if initial_count >= 50 and len(options_data) < min_rows_for_stability:
        relaxed = _apply_liquidity_filters(
            base_options,
            spread_limit=0.50,
            min_volume=None,
            min_open_interest=None,
        )
        if len(relaxed) > len(options_data):
            logger.warning(
                "[clean_options_data] Strict liquidity filters retained %s/%s rows; "
                "relaxing volume/openInterest to retain %s rows.",
                len(options_data), initial_count, len(relaxed),
            )
            options_data = relaxed

    if initial_count >= 50 and len(options_data) < min_rows_for_stability:
        relaxed_spread = _apply_liquidity_filters(
            base_options,
            spread_limit=1.00,
            min_volume=None,
            min_open_interest=None,
        )
        if len(relaxed_spread) > len(options_data):
            logger.warning(
                "[clean_options_data] Still sparse after first fallback (%s rows); "
                "relaxing spread cap to 100%% to retain %s rows.",
                len(options_data), len(relaxed_spread),
            )
            options_data = relaxed_spread

    filtered_count = initial_count - len(options_data)
    if filtered_count > 0:
        logger.info(f"[clean_options_data] Filtered out {filtered_count} illiquid/invalid options from {initial_count} total.")

    # 4. Final formatting
    options_data = options_data[['strike', 'mid', 'type', 'TTE (days)', 'expiration']].copy()
    options_data['expiration'] = pd.to_datetime(options_data['expiration'])
    if not isinstance(options_data['type'].dtype, pd.CategoricalDtype):
        options_data['type'] = options_data['type'].astype('category')
    options_data['type'] = options_data['type'].cat.remove_unused_categories()
    logger.info("[clean_options_data] Options data processing complete.")
    return options_data.reset_index(drop=True)


def estimate_correlation_matrix(
    symbols: list[str],
    period: str = "1y",
    interval: str = "1d",
) -> np.ndarray:
    """Estimate correlation matrix from historical log returns.

    Uses Pearson correlation on daily log returns. Ensures the result is
    positive semi-definite via eigenvalue clipping.

    Args:
        symbols: List of ticker symbols.
        period: Historical lookback period (yfinance format, e.g. "1y", "6mo").
        interval: Data frequency (e.g. "1d").

    Returns:
        Correlation matrix of shape (n_symbols, n_symbols).
    """
    symbols = [validate_symbol(s) for s in symbols]
    n = len(symbols)

    if n < 2:
        return np.eye(n)

    # Fetch historical close prices
    log_returns = {}
    for sym in symbols:
        try:
            ticker = yf.Ticker(sym)
            hist = ticker.history(period=period, interval=interval)
        except Exception as e:
            logger.warning(f"[estimate_correlation_matrix] Failed to fetch history for {sym}: {e}. Using 0 correlation.")
            log_returns[sym] = None
            continue
        if hist.empty or len(hist) < 20:
            logger.warning(f"[estimate_correlation_matrix] Insufficient history for {sym}, using 0 correlation.")
            log_returns[sym] = None
            continue
        prices = hist["Close"].dropna()
        log_returns[sym] = np.log(prices / prices.shift(1)).dropna()

    # Build aligned DataFrame of returns
    valid_returns = {sym: series for sym, series in log_returns.items() if series is not None}
    if len(valid_returns) < 2:
        logger.warning("[estimate_correlation_matrix] Insufficient valid return series, returning identity matrix.")
        return np.eye(n)

    returns_df = pd.DataFrame(valid_returns).dropna()

    if len(returns_df) < 20:
        logger.warning("[estimate_correlation_matrix] Insufficient overlapping data, returning identity matrix.")
        return np.eye(n)

    corr = returns_df.corr().values

    # Ensure positive semi-definiteness via eigenvalue clipping
    eigenvalues, eigenvectors = np.linalg.eigh(corr)
    eigenvalues = np.maximum(eigenvalues, 1e-8)
    corr = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T

    # Re-normalize diagonal to 1.0
    d = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d, d)

    logger.info(f"[estimate_correlation_matrix] Correlation matrix estimated from {len(returns_df)} observations.")
    return corr
