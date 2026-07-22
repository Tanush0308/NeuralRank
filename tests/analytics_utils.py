import pytest
from unittest.mock import AsyncMock, MagicMock

@pytest.fixture
def mock_db_session():
    session = AsyncMock()
    return session

def mock_scalar_result(value):
    mock_result = MagicMock()
    mock_result.scalar.return_value = value
    return mock_result

def mock_fetchall_result(rows):
    mock_result = MagicMock()
    mock_result.fetchall.return_value = rows
    return mock_result

def mock_fetchone_result(row):
    mock_result = MagicMock()
    mock_result.fetchone.return_value = row
    return mock_result
