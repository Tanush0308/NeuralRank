import pytest
import asyncio
from unittest.mock import patch, AsyncMock
from backend.analytics_engine.dashboard import DashboardService
from backend.analytics_engine.schemas import AnalyticsDashboard
from tests.analytics_utils import mock_db_session

@patch("backend.analytics_engine.metrics.get_total_searches", return_value=100)
@patch("backend.analytics_engine.metrics.get_searches_today", return_value=50)
@patch("backend.analytics_engine.metrics.get_searches_last_7_days", return_value=90)
@patch("backend.analytics_engine.metrics.get_unique_queries", return_value=40)
@patch("backend.analytics_engine.metrics.get_unique_sessions", return_value=30)
@patch("backend.analytics_engine.quality.get_ctr", return_value=0.25)
@patch("backend.analytics_engine.quality.get_average_click_position", return_value=1.5)
@patch("backend.analytics_engine.quality.get_average_dwell_time", return_value=30.0)
@patch("backend.analytics_engine.quality.get_zero_result_rate", return_value=0.1)
@patch("backend.analytics_engine.quality.get_query_reformulation_rate", return_value=0.05)
@patch("backend.analytics_engine.performance.get_average_latency", return_value=120.0)
@patch("backend.analytics_engine.performance.get_percentile_latency", return_value=150.0)
@patch("backend.analytics_engine.performance.get_maximum_latency", return_value=500.0)
@patch("backend.analytics_engine.performance.get_minimum_latency", return_value=50.0)
@patch("backend.analytics_engine.metrics.get_searches_per_minute", return_value=5.0)
@patch("backend.analytics_engine.performance.get_cache_hit_rate", return_value=0.8)
@patch("backend.analytics_engine.aggregations.get_top_queries", return_value=[])
@patch("backend.analytics_engine.aggregations.get_trending_queries", return_value=[])
@patch("backend.analytics_engine.aggregations.get_popular_documents", return_value=[])
@patch("backend.analytics_engine.performance.get_gpu_metrics")
def test_generate_dashboard(
    mock_gpu_metrics,
    mock_pop_docs,
    mock_trend,
    mock_top,
    mock_chr,
    mock_spm,
    mock_minl,
    mock_maxl,
    mock_p95,
    mock_avgl,
    mock_qrr,
    mock_zrr,
    mock_adt,
    mock_acp,
    mock_ctr,
    mock_us,
    mock_uq,
    mock_s7,
    mock_st,
    mock_ts,
    mock_db_session
):
    async def run():
        from backend.analytics_engine.schemas import GPUHealth
        mock_gpu_metrics.return_value = GPUHealth(available=False)
        
        dashboard = await DashboardService.generate_dashboard(mock_db_session)
        assert isinstance(dashboard, AnalyticsDashboard)
        assert dashboard.overview.total_searches == 100
        assert dashboard.search_quality.ctr == 0.25
        assert dashboard.performance.average_latency == 120.0
        assert dashboard.system_health.gpu == "unavailable"
    asyncio.run(run())
