import pytest
from risk_calculator.stock_utils import fetch_stock_price, fetch_options_data, scrape_stock_data
from pathlib import Path
import pyarrow.parquet as pq
import pandas as pd

def test_happy_path(test_symbol, mocker):
    # Mock option chain data
    mock_calls = pd.DataFrame({
        'strike': [100], 'bid': [1.0], 'ask': [1.1], 'lastPrice': [1.05]
    })
    mock_puts = pd.DataFrame({
        'strike': [100], 'bid': [0.9], 'ask': [1.0], 'lastPrice': [0.95]
    })
    
    # Mock yfinance responses
    mocker.patch('yfinance.Ticker.fast_info', {'last_price': 150.0})
    mocker.patch('yfinance.Ticker.options', ['2024-01-01'])
    mocker.patch('yfinance.Ticker.option_chain', 
                 return_value=type('OptionChain', (), {
                     'calls': mock_calls,
                     'puts': mock_puts
                 }))
    
    # Test full workflow
    scrape_stock_data(test_symbol, process=True)
    
    # Verify file creation
    assert Path(f"data/{test_symbol}.parquet").exists()
    
    # Test price fetch
    price = fetch_stock_price(test_symbol)
    assert price == 150.0
    
    # Test options fetch
    options = fetch_options_data(test_symbol)
    assert not options.empty
    assert set(options.columns) == {'strike', 'mid', 'type', 'TTE (days)'}

def test_metadata_integrity(test_symbol, mock_options_data, temp_data_dir):
    from risk_calculator.stock_utils import save_data
    
    # Save test data
    test_price = 123.45
    save_data(test_symbol, mock_options_data, test_price)
    
    # Verify metadata
    meta = pq.read_metadata(f"data/{test_symbol}.parquet").metadata
    assert abs(float(meta[b"last_price"]) - test_price) < 0.001

def test_force_refresh(test_symbol, mocker):
    # Mock price data
    mock_price = pd.DataFrame({'last_price': [150.0]})
    
    # Mock scraping to count calls
    mock_scrape = mocker.patch('risk_calculator.stock_utils.scrape_stock_data')
    mocker.patch('risk_calculator.stock_utils._retrieve_local_data',
                 return_value=mock_price)
    
    # First call - normal
    price1 = fetch_stock_price(test_symbol)
    assert mock_scrape.call_count == 1
    
    # Force refresh
    price2 = fetch_stock_price(test_symbol, force=True)
    assert mock_scrape.call_count == 2
    assert price1 == price2