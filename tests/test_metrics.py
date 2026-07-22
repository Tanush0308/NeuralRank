import pytest
import asyncio
from backend.analytics_engine.metrics import get_total_searches, get_cache_hit_rate, get_searches_per_minute
from tests.analytics_utils import mock_db_session, mock_scalar_result

def test_get_total_searches(mock_db_session):
    async def run():
        mock_db_session.execute.return_value = mock_scalar_result(100)
        result = await get_total_searches(mock_db_session)
        assert result == 100
    asyncio.run(run())

def test_get_total_searches_empty(mock_db_session):
    async def run():
        mock_db_session.execute.return_value = mock_scalar_result(None)
        result = await get_total_searches(mock_db_session)
        assert result == 0
    asyncio.run(run())

def test_get_cache_hit_rate_empty(mock_db_session):
    async def run():
        mock_db_session.execute.return_value = mock_scalar_result(0)
        result = await get_cache_hit_rate(mock_db_session)
        assert result == 0.0
    asyncio.run(run())

def test_get_cache_hit_rate(mock_db_session):
    async def run():
        mock_db_session.execute.side_effect = [
            mock_scalar_result(100),  # total
            mock_scalar_result(25),   # hits
        ]
        result = await get_cache_hit_rate(mock_db_session)
        assert result == 0.25
    asyncio.run(run())
