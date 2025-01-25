import pytest
from pathlib import Path
from risk_calculator.stock_utils import fetch_stock_price, scrape_stock_data

def test_invalid_symbol():
    with pytest.raises(ValueError):
        scrape_stock_data("INVALID$$$")

def test_corrupted_file(test_symbol, mocker):
    # Create invalid parquet file
    with open(f"data/{test_symbol}.parquet", 'w') as f:
        f.write("corrupted data")
    
    # Should trigger re-scrape
    with pytest.raises(Exception):
        fetch_stock_price(test_symbol)
    
    # Verify new file was created
    assert Path(f"data/{test_symbol}.parquet").stat().st_size > 0

def test_empty_options(test_symbol, mocker):
    # Mock empty options
    mocker.patch('yfinance.Ticker.options', [])
    mocker.patch('yfinance.Ticker.fast_info', {'last_price': 150.0})
    
    with pytest.raises(ValueError):
        scrape_stock_data(test_symbol)