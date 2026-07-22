import datetime
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, distinct
from backend.analytics.models import SearchLog, ClickLog, SessionLog

async def get_total_searches(db: AsyncSession) -> int:
    result = await db.execute(select(func.count(SearchLog.search_id)))
    return result.scalar() or 0

async def get_searches_today(db: AsyncSession) -> int:
    today = datetime.datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    result = await db.execute(select(func.count(SearchLog.search_id)).where(SearchLog.timestamp >= today))
    return result.scalar() or 0

async def get_searches_last_7_days(db: AsyncSession) -> int:
    seven_days_ago = datetime.datetime.utcnow() - datetime.timedelta(days=7)
    result = await db.execute(select(func.count(SearchLog.search_id)).where(SearchLog.timestamp >= seven_days_ago))
    return result.scalar() or 0

async def get_total_clicks(db: AsyncSession) -> int:
    result = await db.execute(select(func.count(ClickLog.click_id)))
    return result.scalar() or 0

async def get_total_sessions(db: AsyncSession) -> int:
    result = await db.execute(select(func.count(SessionLog.session_id)))
    return result.scalar() or 0

async def get_unique_queries(db: AsyncSession) -> int:
    result = await db.execute(select(func.count(distinct(SearchLog.normalized_query))))
    return result.scalar() or 0

async def get_unique_sessions(db: AsyncSession) -> int:
    result = await db.execute(select(func.count(distinct(SearchLog.session_id))))
    return result.scalar() or 0

async def get_average_latency(db: AsyncSession) -> float:
    result = await db.execute(select(func.avg(SearchLog.latency_ms)))
    val = result.scalar()
    return float(val) if val is not None else 0.0

async def get_average_results_returned(db: AsyncSession) -> float:
    result = await db.execute(select(func.avg(SearchLog.result_count)))
    val = result.scalar()
    return float(val) if val is not None else 0.0

async def get_average_search_duration(db: AsyncSession) -> float:
    result = await db.execute(select(func.avg(SearchLog.latency_ms)))
    val = result.scalar()
    return float(val) if val is not None else 0.0

async def get_cache_hit_rate(db: AsyncSession) -> float:
    total_result = await db.execute(select(func.count(SearchLog.search_id)))
    total = total_result.scalar() or 0
    if total == 0:
        return 0.0
    hit_result = await db.execute(select(func.count(SearchLog.search_id)).where(SearchLog.cache_hit == True))
    hits = hit_result.scalar() or 0
    return hits / total

async def get_searches_per_minute(db: AsyncSession) -> float:
    min_time_result = await db.execute(select(func.min(SearchLog.timestamp)))
    max_time_result = await db.execute(select(func.max(SearchLog.timestamp)))
    min_time = min_time_result.scalar()
    max_time = max_time_result.scalar()
    if not min_time or not max_time:
        return 0.0
    
    delta_minutes = (max_time - min_time).total_seconds() / 60.0
    if delta_minutes <= 0:
        return 0.0
        
    total_result = await db.execute(select(func.count(SearchLog.search_id)))
    total = total_result.scalar() or 0
    return float(total / delta_minutes)
