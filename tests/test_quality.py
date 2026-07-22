import pytest
import asyncio
from backend.analytics_engine.quality import get_ctr, get_zero_result_rate, get_query_reformulation_rate, get_failed_queries
from tests.analytics_utils import mock_db_session, mock_scalar_result, mock_fetchone_result, mock_fetchall_result

def test_get_ctr(mock_db_session):
    async def run():
        mock_db_session.execute.side_effect = [
            mock_scalar_result(200),  # total searches
            mock_scalar_result(50),   # clicked searches
        ]
        result = await get_ctr(mock_db_session)
        assert result == 0.25
    asyncio.run(run())

def test_get_ctr_empty(mock_db_session):
    async def run():
        mock_db_session.execute.side_effect = [
            mock_scalar_result(0),
        ]
        result = await get_ctr(mock_db_session)
        assert result == 0.0
    asyncio.run(run())

def test_get_zero_result_rate(mock_db_session):
    async def run():
        mock_db_session.execute.side_effect = [
            mock_scalar_result(100),
            mock_scalar_result(10),
        ]
        result = await get_zero_result_rate(mock_db_session)
        assert result == 0.1
    asyncio.run(run())

def test_get_query_reformulation_rate(mock_db_session):
    async def run():
        mock_db_session.execute.return_value = mock_fetchone_result((100, 15))
        result = await get_query_reformulation_rate(mock_db_session)
        assert result == 0.15
    asyncio.run(run())

def test_get_failed_queries(mock_db_session):
    async def run():
        mock_db_session.execute.return_value = mock_fetchall_result([
            ("python tutorial", 50),
            ("learn rust", 20)
        ])
        result = await get_failed_queries(mock_db_session)
        assert len(result) == 2
        assert result[0].query == "python tutorial"
        assert result[0].count == 50
    asyncio.run(run())
