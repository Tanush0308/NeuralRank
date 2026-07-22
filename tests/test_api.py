import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.analytics_engine.router import router as analytics_router
from unittest.mock import patch

app = FastAPI()
app.include_router(analytics_router, prefix="/api/analytics")
client = TestClient(app)

def override_get_async_db():
    from tests.analytics_utils import mock_db_session
    from unittest.mock import AsyncMock
    return AsyncMock()

@pytest.fixture(autouse=True)
def mock_dependencies():
    from backend.database.session import get_async_db
    app.dependency_overrides[get_async_db] = override_get_async_db
    yield
    app.dependency_overrides = {}

@patch("backend.analytics_engine.dashboard.DashboardService.generate_dashboard")
def test_get_dashboard(mock_generate, mock_dependencies):
    from backend.analytics_engine.schemas import AnalyticsDashboard, SearchOverview, SearchQuality, PerformanceMetrics, PopularContent, SystemHealth
    mock_generate.return_value = AnalyticsDashboard(
        overview=SearchOverview(total_searches=10, searches_today=5, searches_last_7_days=10, unique_queries=2, unique_sessions=2),
        search_quality=SearchQuality(ctr=0.5, average_click_position=1.0, average_dwell_time=10.0, zero_result_rate=0.0, reformulation_rate=0.0),
        performance=PerformanceMetrics(average_latency=100.0, p95_latency=120.0, maximum_latency=200.0, minimum_latency=50.0, searches_per_minute=1.0, cache_hit_rate=0.5, cache_miss_rate=0.5),
        popular_content=PopularContent(top_queries=[], trending_queries=[], popular_documents=[]),
        system_health=SystemHealth(database="healthy", redis="healthy", elasticsearch="healthy", qdrant="healthy", gpu="unavailable")
    )
    
    response = client.get("/api/analytics/dashboard")
    assert response.status_code == 200
    data = response.json()
    assert "overview" in data
    assert data["overview"]["total_searches"] == 10

@patch("backend.analytics_engine.performance.get_gpu_metrics")
def test_get_system_health(mock_gpu):
    from backend.analytics_engine.schemas import GPUHealth
    mock_gpu.return_value = GPUHealth(available=False)
    
    response = client.get("/api/analytics/system")
    assert response.status_code == 200
    data = response.json()
    assert data["database"] == "healthy"
    assert data["gpu"] == "unavailable"
