"""This module contains utility functions for fetching and processing stock data."""

import yfinance as yf
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
import logging
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import requests
import pyarrow.parquet as pq
import pyarrow as pa
from pathlib import Path


logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def save_data(symbol, options_df, last_price):
    """Atomic write with transaction-like safety."""
    Path("data").mkdir(parents=True, exist_ok=True)  # Organized storage directory
    path = f"data/{symbol}.parquet"
    temp_path = f"data/.tmp_{symbol}.parquet"

    metadata = {
        b"last_price": str(last_price).encode("utf-8"),
        b"symbol": symbol.encode("utf-8"),
        b"saved_at": pd.Timestamp.now().isoformat().encode("utf-8"),
        b"schema_version": b"1.1",
    }

    try:
        # Convert to Arrow table with metadata
        table = pa.Table.from_pandas(options_df)
        table = table.replace_schema_metadata(metadata)
        
        # Write to temporary file first
        pq.write_table(table, temp_path, compression='zstd')
        
        # Atomic rename (POSIX-compliant systems only)
        Path(temp_path).rename(path)
        
    except Exception as e:
        logger.error(f"Save failed for {symbol}: {str(e)}")
        # Clean up temporary file on failure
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


def _retrieve_local_data (symbol: str, data_type: str, force: bool) -> pd.DataFrame:
        """Retrieve local data stored in parquet file."""
        logger.debug(f"[_retrieve_local_data] Attempting to retrieve {data_type} for {symbol} (force={force})...")
        if force:
            logger.warning("[_retrieve_local_data] Force scrape triggered. Data will not be retrieved locally.")
            raise FileNotFoundError("forcing scrape")
        try:
            if data_type == "last_price":
                metadata = pq.read_metadata(f"data/{symbol}.parquet").metadata
                raw = metadata[b"last_price"]
                return pd.DataFrame({"last_price" : [float(raw.decode("utf-8"))]})
            df = pd.read_parquet(f"data/{symbol}.parquet")
            return df
        except (FileNotFoundError, KeyError):
            logger.error(f"[_retrieve_local_data] {data_type} not found in local storage for {symbol}. Raising exception.")
            raise FileNotFoundError(f"{data_type} not found in local storage for {symbol}")



def _fetch_with_fallback(symbol: str, data_type: str, force: bool, process_func=None) -> pd.DataFrame:
    """
    Fetch data, falling back to scrape if local data is unavailable.

    Args:
        symbol (str): Stock ticker symbol.
        data_type (str): Type of data to fetch (e.g., "options_data" or "last_price").
        force (bool): Force a scrape if True.
        process_func (Callable, optional): Function to process the retrieved data.

    Returns:
        pd.DataFrame: Retrieved or processed data.

    Raises:
        ValueError: If scraping fails.
    """
    max_retries = 3
    logger.info(f"[_fetch_with_fallback] Fetching {data_type} for {symbol} (force={force})...")
    for attempt in range(max_retries):
        try:
            # Attempt to retrieve local data
            data = _retrieve_local_data(symbol, data_type, force)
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
            force = False  # Reset force after the initial scrape
    raise RuntimeError(f"[_fetch_with_fallback] Max retries exceeded for {symbol}.")

def fetch_options_data(symbol: str, process: bool = False, force: bool = False) -> pd.DataFrame:
    """
    Fetch options data for the given symbol.

    Args:
        symbol (str): Stock ticker symbol.
        process (bool): Whether to process the data.
        force (bool): Whether to force a scrape.

    Returns:
        pd.DataFrame: Options data.
    """
    logger.info(f"[fetch_options_data] Starting fetch for {symbol} (process={process}, force={force}).")
    return _fetch_with_fallback(symbol, 'options_data', force, clean_options_data if process else None)


def fetch_stock_price(symbol: str, force: bool = False) -> float:
    """
    Fetch the latest stock price for the given symbol.

    Args:
        symbol (str): Stock ticker symbol.
        force (bool): Whether to force a scrape.

    Returns:
        float: Latest stock price.
    """
    logger.info(f"[fetch_stock_price] Fetching stock price for {symbol} (force={force})...")
    price = _fetch_with_fallback(symbol, 'last_price', force)["last_price"].iloc[0]
    logger.info(f"[fetch_stock_price] Retrieved stock price for {symbol}: {price}")
    return price


def scrape_stock_data(symbol: str, process: bool = False) -> None:
    """
    Scrape data from Yahoo Finance for the given symbol.

    Args:
        symbol (str): Stock ticker symbol.
        process (bool): Whether to process the options data.
    """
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
        options_data =  clean_options_data(options_data)
    
    save_data(symbol, options_data, last_price)
    logger.info(f"[scrape_stock_data] Data for {symbol} scraped and saved successfully.")


def  process_option_chain_data(option_chain: yf.ticker.Ticker.option_chain, expiration_date: str) -> pd.DataFrame:
    """
    Processes an option chain by combining call and put options data into a single DataFrame
    and appending an expiration date.

    Args:
        option_chain (yf.ticker.Ticker.option_chain): The option chain for a given expiration date.
        expiration_date (str): The expiration date of the options.

    Returns:
        pd.DataFrame: A combined DataFrame containing calls and puts with the expiration date added.
    """
    logger.debug(f"[process_option_chain_data] Processing options chain for expiration date: {expiration_date}...")
    calls, puts = option_chain.calls, option_chain.puts
    calls['type'], puts['type'] = 'Call', 'Put'
    opts = pd.concat([calls, puts], ignore_index=True)
    opts['expiration'] = expiration_date
    opts['type'] = opts['type'].astype('category')
    return opts


def  clean_options_data(options_data: pd.DataFrame):
    """
    Process raw options data into a cleaned DataFrame.

    Args:
        options_data (pd.DataFrame): Raw options data.

    Returns:
        pd.DataFrame: Processed options data. Columns: strike, mid, type, TTE (days).
    """
    logger.info("[clean_options_data] Cleaning and preparing options data.")
    options_data['mid'] = round((options_data['bid'] + options_data['ask']) / 2, 2)
    today = pd.Timestamp.today().normalize()
    options_data['TTE (days)'] = (pd.to_datetime(options_data['expiration']).dt.normalize() - today).dt.days
    
    options_data = options_data[options_data['TTE (days)'] > 0]
    options_data = options_data[['strike', 'mid', 'type', 'TTE (days)', 'expiration']]
    logger.info("[clean_options_data] Options data processing complete.")
    options_data['expiration'] = pd.to_datetime(options_data['expiration'])
    options_data['type'] = options_data['type'].cat.remove_unused_categories()
    return options_data.reset_index(drop=True)
