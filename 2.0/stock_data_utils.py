import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
from datetime import date


def __get_local__ (symbol, type, force):
        if force:
            raise Exception("forcing scrape")
        with pd.HDFStore("{}_needed_data.h5".format(symbol)) as store:
            return store[type]

# returns selected options data in the form of a pd.DataFrame
# force = True forces a scrape, force = False uses locally stored data if it exists
def get_options_data(symbol, process = False, force = False):
    try:
        options_data = __get_local__ (symbol, 'options_data', force) if not process else  process_options_data(__get_local__ (symbol, 'options_data', force))
        return options_data
    except:
        scrape_data(symbol)
        return get_options_data(symbol, process)

def stock_price(symbol, force = False):
    try:
        last_price = __get_local__(symbol, 'last_price', force)[0]
        return last_price
    except:
        scrape_data(symbol)
        return stock_price(symbol)

# gets data from yfinanance library
# stores last_price, options_data
def scrape_data(symbol, process = False):
    print("scraping...")
    
    ticker = yf.Ticker(symbol)
    
    last_price = round(ticker.fast_info['last_price'], 2)

    expirations = ticker.options
    options_data = pd.DataFrame()
    
    for expiration_date in expirations:
        options = ticker.option_chain(expiration_date)
        
        calls, puts = options.calls, options.puts
        calls['type'], puts['type']  = 'Call', 'Put'
        opts = pd.concat([calls, puts])
        opts['expiration'] = expiration_date
    
        options_data = pd.concat([options_data, opts])
        
    if process:
        options_data = process_options_data(options_data)
    
    with pd.HDFStore("{}_needed_data.h5".format(symbol)) as store:
        store['options_data'] = options_data.reset_index(drop = True)
        store['last_price'] = pd.Series([last_price])

# results in dataframe containing columns strike, mid, type, TTE (days)
def process_options_data(options_data):
    options_data['mid'] = round((options_data['bid'] + options_data['ask'])/2,2)
    options_data[['type', 'mid']] = options_data[['mid', 'type']]
    options_data = options_data.rename(columns = {'type': 'mid', 'mid': 'type'})
    today = pd.Timestamp.today().normalize()
    options_data['TTE (days)'] = (pd.to_datetime(options_data['expiration']).dt.normalize() - today).dt.days
    mask = options_data['TTE (days)'] != 0
    options_data = options_data[mask]
    options_data = options_data.drop(columns=['bid', 'ask', 'lastPrice', 'impliedVolatility', 'contractSymbol', 'lastTradeDate', 'change', 'percentChange', 'volume', 'openInterest', 'inTheMoney', 'contractSize', 'currency', 'expiration'])
    return options_data.reset_index(drop = True)