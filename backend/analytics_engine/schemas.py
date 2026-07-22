from pydantic import BaseModel
from typing import List, Optional, Dict, Any

class ChartData(BaseModel):
    labels: List[str]
    values: List[float]

class SearchOverview(BaseModel):
    total_searches: int
    searches_today: int
    searches_last_7_days: int
    unique_queries: int
    unique_sessions: int

class SearchQuality(BaseModel):
    ctr: float
    average_click_position: float
    average_dwell_time: float
    zero_result_rate: float
    reformulation_rate: float

class PerformanceMetrics(BaseModel):
    average_latency: float
    p95_latency: float
    maximum_latency: float
    minimum_latency: float
    searches_per_minute: float
    cache_hit_rate: float
    cache_miss_rate: float

class GPUHealth(BaseModel):
    available: bool
    device: Optional[str] = None
    memory_allocated_mb: Optional[int] = None
    memory_reserved_mb: Optional[int] = None

class SystemHealth(BaseModel):
    database: str
    redis: str
    elasticsearch: str
    qdrant: str
    gpu: str

class FailedQuery(BaseModel):
    query: str
    count: int
    reason: str

class PopularQuery(BaseModel):
    query: str
    count: int

class TrendingQuery(BaseModel):
    query: str
    growth_percentage: float

class PopularDocument(BaseModel):
    document_id: str
    clicks: int

class PopularContent(BaseModel):
    top_queries: List[PopularQuery]
    trending_queries: List[TrendingQuery]
    popular_documents: List[PopularDocument]

class AnalyticsDashboard(BaseModel):
    overview: SearchOverview
    search_quality: SearchQuality
    performance: PerformanceMetrics
    popular_content: PopularContent
    system_health: SystemHealth
    
class DailyReport(BaseModel):
    searches: int
    clicks: int
    ctr: float
    average_latency: float
    cache_hit_rate: float
    gpu_info: GPUHealth
    top_queries: List[PopularQuery]
    failed_queries: List[FailedQuery]
    zero_result_rate: float
    system_health: SystemHealth
