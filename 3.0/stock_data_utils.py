"""This module contains utility functions for fetching and processing stock data."""

import yfinance as yf
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def _get_local (symbol: str, data_type: str, force: bool) -> pd.DataFrame:
        """Retrieve local data stored in HDF5 file."""
        logger.debug(f"Attempting to retrieve {data_type} for {symbol} (force={force})...")
        if force:
            logger.warning("Force scrape triggered. Data will not be retrieved locally.")
            raise Exception("forcing scrape")
        try:
            with pd.HDFStore(f"{symbol}_needed_data.h5") as store:
                return store[data_type]
        except (FileNotFoundError, KeyError):
            logger.error(f"{data_type} not found in local storage for {symbol}.")
            raise


def get_options_data(symbol: str, process: bool = False, force: bool = False) -> pd.DataFrame:
    """
    Fetch options data for the given symbol.

    Args:
        symbol (str): Stock ticker symbol.
        process (bool): Whether to process the data.
        force (bool): Whether to force a scrape.

    Returns:
        pd.DataFrame: Options data.
    """
    logger.info(f"Fetching options data for {symbol} (process={process}, force={force})...")
    while True:
        try:
            options_data = (
                _get_local (symbol, 'options_data', force)
                if not process
                else  process_options_data(_get_local (symbol, 'options_data', force))
                )
            logger.info(f"Options data for {symbol} successfully retrieved.")
            return options_data
        except (FileNotFoundError, KeyError):
            logger.warning(f"Local options data for {symbol} not found. Proceeding to scrape.")
            scrape_data(symbol)
            force = False


def stock_price(symbol: str, force: bool = False) -> float:
    """
    Fetch the latest stock price for the given symbol.

    Args:
        symbol (str): Stock ticker symbol.
        force (bool): Whether to force a scrape.

    Returns:
        float: Latest stock price.
    """
    logger.info(f"Fetching stock price for {symbol} (force={force})...")
    while True:
        try:
            last_price = _get_local(symbol, 'last_price', force)[0]
            logger.info(f"Stock price for {symbol} successfully retrieved.")
            return last_price
        except:
            logger.warning(f"Local options data for {symbol} not found. Proceeding to scrape.")
            scrape_data(symbol)
            force = False


def scrape_data(symbol: str, process: bool = False) -> None:
    """
    Scrape data from Yahoo Finance for the given symbol.

    Args:
        symbol (str): Stock ticker symbol.
        process (bool): Whether to process the options data.
    """
    logger.info(f"Scraping data for symbol: {symbol}...")    
    ticker = yf.Ticker(symbol)
    try:
        last_price = round(ticker.fast_info['last_price'], 2)
        expirations = ticker.options
    except KeyError:
        logger.info(f"Failed to retrieve data for symbol: {symbol}")
        raise ValueError(f"Failed to retrieve data for symbol: {symbol}")
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(_process_option_chain, ticker.option_chain(date), date)
            for date in expirations
        ]
        logger.info(f"Submitted {len(futures)} expiration dates.")
        data_frames = [f.result() for f in futures]

    options_data = pd.concat(data_frames, ignore_index=True)

    if process:
        logger.info("Processing scraped options data.")
        options_data = process_options_data(options_data)
    
    with pd.HDFStore(f"{symbol}_needed_data.h5") as store:
        store['options_data'] = options_data.reset_index(drop = True)
        store['last_price'] = pd.Series([last_price])
    logger.info(f"Data for {symbol} scraped and saved successfully.")


def _process_option_chain(option_chain: yf.ticker.OptionChain, expiration_date: str) -> pd.DataFrame:
    """
    Processes an option chain by combining call and put options data into a single DataFrame
    and appending an expiration date.

    Args:
        option_chain (yf.ticker.OptionChain): The option chain for a given expiration date.
        expiration_date (str): The expiration date of the options.

    Returns:
        pd.DataFrame: A combined DataFrame containing calls and puts with the expiration date added.
    """
    logger.debug(f"Processing options chain for expiration date: {expiration_date}...")
    calls, puts = option_chain.calls, option_chain.puts
    calls['type'], puts['type'] = 'Call', 'Put'
    opts = pd.concat([calls, puts], ignore_index=True)
    opts['expiration'] = expiration_date
    return opts


# results in dataframe containing columns strike, mid, type, TTE (days)
def process_options_data(options_data: pd.DataFrame):
    """
    Process raw options data into a cleaned DataFrame.

    Args:
        options_data (pd.DataFrame): Raw options data.

    Returns:
        pd.DataFrame: Processed options data.
    """
    logger.info("Processing options data...")
    options_data['mid'] = round((options_data['bid'] + options_data['ask']) / 2, 2)
    today = pd.Timestamp.today().normalize()
    options_data['TTE (days)'] = (pd.to_datetime(options_data['expiration']).dt.normalize() - today).dt.days
    
    options_data = options_data[options_data['TTE (days)'] > 0]
    options_data = options_data[['strike', 'mid', 'type', 'TTE (days)']]
    logger.info("Options data processing complete.")
    return options_data.reset_index(drop=True)
