import pytest
import pandas as pd
from pathlib import Path
import shutil
import sys

# Add project root to Python path
root_dir = Path(__file__).parent.parent.parent
sys.path.insert(0, str(root_dir))

@pytest.fixture(scope="module")
def temp_data_dir(tmp_path_factory):
    """Create temporary data directory for tests"""
    path = tmp_path_factory.mktemp("test_data")
    yield path
    shutil.rmtree(str(path))  # Cleanup after tests

@pytest.fixture
def mock_options_data():
    """Sample options DataFrame for testing"""
    return pd.DataFrame({
        'strike': [100, 105],
        'mid': [2.5, 3.0],
        'type': ['Call', 'Put'],
        'TTE (days)': [7, 14]
    })

@pytest.fixture
def test_symbol():
    return "TEST"
