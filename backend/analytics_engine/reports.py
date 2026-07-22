import asyncio
from sqlalchemy.ext.asyncio import AsyncSession
from backend.analytics_engine.schemas import DailyReport, SystemHealth
from backend.analytics_engine import metrics, quality, performance, aggregations

async def generate_daily_report(db: AsyncSession) -> DailyReport:
    # Gather metrics for the daily report sequentially
    # SQLAlchemy AsyncSession does not support concurrent operations
    searches = await metrics.get_searches_today(db)
    clicks = await metrics.get_total_clicks(db)
    ctr = await quality.get_ctr(db)
    average_latency = await performance.get_average_latency(db)
    cache_hit_rate = await performance.get_cache_hit_rate(db)
    top_queries = await aggregations.get_top_queries(db)
    failed_queries = await quality.get_failed_queries(db)
    zero_result_rate = await quality.get_zero_result_rate(db)
    
    gpu_info = performance.get_gpu_metrics()
    
    system_health = SystemHealth(
        database="healthy",
        redis="healthy",
        elasticsearch="healthy",
        qdrant="healthy",
        gpu="healthy" if gpu_info.available else "unavailable"
    )
    
    return DailyReport(
        searches=searches,
        clicks=clicks,
        ctr=ctr,
        average_latency=average_latency,
        cache_hit_rate=cache_hit_rate,
        gpu_info=gpu_info,
        top_queries=top_queries,
        failed_queries=failed_queries,
        zero_result_rate=zero_result_rate,
        system_health=system_health
    )
