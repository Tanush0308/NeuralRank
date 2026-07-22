from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List
from backend.database.session import get_async_db
from backend.analytics_engine import dashboard, performance, quality, aggregations
from backend.analytics_engine.schemas import (
    AnalyticsDashboard, 
    PerformanceMetrics, 
    SearchQuality, 
    PopularQuery, 
    TrendingQuery, 
    PopularDocument, 
    FailedQuery,
    SystemHealth
)

router = APIRouter()

@router.get("/dashboard", response_model=AnalyticsDashboard)
async def get_dashboard(db: AsyncSession = Depends(get_async_db)):
    return await dashboard.DashboardService.generate_dashboard(db)

@router.get("/performance", response_model=PerformanceMetrics)
async def get_performance(db: AsyncSession = Depends(get_async_db)):
    from backend.analytics_engine.performance import (
        get_average_latency, get_percentile_latency, 
        get_maximum_latency, get_minimum_latency, 
        get_cache_hit_rate
    )
    from backend.analytics_engine.metrics import get_searches_per_minute
    
    avg_lat = await get_average_latency(db)
    p95_lat = await get_percentile_latency(db, 0.95)
    max_lat = await get_maximum_latency(db)
    min_lat = await get_minimum_latency(db)
    spm = await get_searches_per_minute(db)
    cache_hit = await get_cache_hit_rate(db)
    
    return PerformanceMetrics(
        average_latency=avg_lat,
        p95_latency=p95_lat,
        maximum_latency=max_lat,
        minimum_latency=min_lat,
        searches_per_minute=spm,
        cache_hit_rate=cache_hit,
        cache_miss_rate=1.0 - cache_hit if cache_hit > 0 else 0.0
    )

@router.get("/search-quality", response_model=SearchQuality)
async def get_search_quality(db: AsyncSession = Depends(get_async_db)):
    ctr = await quality.get_ctr(db)
    acp = await quality.get_average_click_position(db)
    adt = await quality.get_average_dwell_time(db)
    zrr = await quality.get_zero_result_rate(db)
    rr = await quality.get_query_reformulation_rate(db)
    
    return SearchQuality(
        ctr=ctr,
        average_click_position=acp,
        average_dwell_time=adt,
        zero_result_rate=zrr,
        reformulation_rate=rr
    )

@router.get("/top-queries", response_model=List[PopularQuery])
async def get_top_queries(db: AsyncSession = Depends(get_async_db)):
    return await aggregations.get_top_queries(db)

@router.get("/trending", response_model=List[TrendingQuery])
async def get_trending(db: AsyncSession = Depends(get_async_db)):
    return await aggregations.get_trending_queries(db)

@router.get("/popular-documents", response_model=List[PopularDocument])
async def get_popular_documents(db: AsyncSession = Depends(get_async_db)):
    return await aggregations.get_popular_documents(db)

@router.get("/failed-queries", response_model=List[FailedQuery])
async def get_failed_queries(db: AsyncSession = Depends(get_async_db)):
    return await quality.get_failed_queries(db)

@router.get("/system", response_model=SystemHealth)
async def get_system_health():
    gpu_health = performance.get_gpu_metrics()
    return SystemHealth(
        database="healthy",
        redis="healthy",
        elasticsearch="healthy",
        qdrant="healthy",
        gpu="healthy" if gpu_health.available else "unavailable"
    )
