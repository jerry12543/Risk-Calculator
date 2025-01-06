"""This module contains utility functions for fetching and processing stock data."""

import yfinance as yf
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
import logging

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def _retrieve_local_data (symbol: str, data_type: str, force: bool) -> pd.DataFrame:
        """Retrieve local data stored in HDF5 file."""
        logger.debug(f"[_retrieve_local_data] Attempting to retrieve {data_type} for {symbol} (force={force})...")
        if force:
            logger.warning("[_retrieve_local_data] Force scrape triggered. Data will not be retrieved locally.")
            raise FileNotFoundError("forcing scrape")
        try:
            with pd.HDFStore(f"{symbol}_needed_data.h5") as store:
                return store[data_type]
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
    logger.info(f"[_fetch_with_fallback] Fetching {data_type} for {symbol} (force={force})...")
    while True:
        try:
            # Attempt to retrieve local data
            data = _retrieve_local_data(symbol, data_type, force)
            if process_func:
                logger.debug(f"[_fetch_with_fallback] Processing {data_type} for {symbol} using {process_func.__name__}.")
                data = process_func(data)
            return data
        except (FileNotFoundError, KeyError):
            logger.warning(f"[_fetch_with_fallback] {data_type} not found locally for {symbol}. Scraping data.")
            scrape_stock_data(symbol)
            force = False  # Reset force after the initial scrape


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
    data = _fetch_with_fallback(symbol, 'last_price', force)
    logger.info(f"[fetch_stock_price] Retrieved stock price for {symbol}: {data[0]}")
    return data[0]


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
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit( process_option_chain_data, ticker.option_chain(date), date)
            for date in expirations
        ]
        logger.info(f"[scrape_stock_data] Submitted {len(futures)} expiration dates.")
        data_frames = [f.result() for f in futures]

    options_data = pd.concat(data_frames, ignore_index=True)

    if process:
        logger.info("[scrape_stock_data] Processing scraped options data.")
        options_data =  clean_options_data(options_data)
    
    with pd.HDFStore(f"{symbol}_needed_data.h5") as store:
        store['options_data'] = options_data.reset_index(drop = True)
        store['last_price'] = pd.Series([last_price])
    logger.info(f"[scrape_stock_data] Data for {symbol} scraped and saved successfully.")


def  process_option_chain_data(option_chain: yf.ticker.OptionChain, expiration_date: str) -> pd.DataFrame:
    """
    Processes an option chain by combining call and put options data into a single DataFrame
    and appending an expiration date.

    Args:
        option_chain (yf.ticker.OptionChain): The option chain for a given expiration date.
        expiration_date (str): The expiration date of the options.

    Returns:
        pd.DataFrame: A combined DataFrame containing calls and puts with the expiration date added.
    """
    logger.debug(f"[process_option_chain_data] Processing options chain for expiration date: {expiration_date}...")
    calls, puts = option_chain.calls, option_chain.puts
    calls['type'], puts['type'] = 'Call', 'Put'
    opts = pd.concat([calls, puts], ignore_index=True)
    opts['expiration'] = expiration_date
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
    options_data = options_data[['strike', 'mid', 'type', 'TTE (days)']]
    logger.info("[clean_options_data] Options data processing complete.")
    return options_data.reset_index(drop=True)
