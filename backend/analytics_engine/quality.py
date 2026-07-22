import datetime
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, distinct, text
from backend.analytics.models import SearchLog, ClickLog, DwellLog
from backend.analytics_engine.schemas import FailedQuery
from typing import List

async def get_ctr(db: AsyncSession) -> float:
    searches_result = await db.execute(select(func.count(SearchLog.search_id)))
    total_searches = searches_result.scalar() or 0
    if total_searches == 0:
        return 0.0
    
    clicked_searches_result = await db.execute(select(func.count(distinct(ClickLog.search_id))))
    clicked_searches = clicked_searches_result.scalar() or 0
    
    return float(clicked_searches / total_searches)

async def get_average_click_position(db: AsyncSession) -> float:
    result = await db.execute(select(func.avg(ClickLog.clicked_rank)))
    val = result.scalar()
    return float(val) if val is not None else 0.0

async def get_average_dwell_time(db: AsyncSession) -> float:
    result = await db.execute(select(func.avg(DwellLog.dwell_seconds)))
    val = result.scalar()
    return float(val) if val is not None else 0.0

async def get_zero_result_rate(db: AsyncSession) -> float:
    total_result = await db.execute(select(func.count(SearchLog.search_id)))
    total_searches = total_result.scalar() or 0
    if total_searches == 0:
        return 0.0
        
    zero_result_searches = await db.execute(select(func.count(SearchLog.search_id)).where(SearchLog.result_count == 0))
    zero_searches = zero_result_searches.scalar() or 0
    
    return float(zero_searches / total_searches)

async def get_bounce_rate(db: AsyncSession) -> float:
    total_result = await db.execute(select(func.count(DwellLog.id)))
    total_dwells = total_result.scalar() or 0
    if total_dwells == 0:
        return 0.0
        
    bounces_result = await db.execute(select(func.count(DwellLog.id)).where(DwellLog.bounce == True))
    bounces = bounces_result.scalar() or 0
    
    return float(bounces / total_dwells)

async def get_failed_queries(db: AsyncSession) -> List[FailedQuery]:
    # Failed Queries: Queries with zero results OR no clicks
    # Returns top 20
    query = """
    SELECT s.normalized_query, COUNT(s.search_id) as c
    FROM analytics_search_logs s
    LEFT JOIN analytics_click_logs c ON s.search_id = c.search_id
    WHERE s.result_count = 0 OR c.search_id IS NULL
    GROUP BY s.normalized_query
    ORDER BY c DESC
    LIMIT 20
    """
    result = await db.execute(text(query))
    rows = result.fetchall()
    
    failed_queries = []
    for row in rows:
        failed_queries.append(FailedQuery(
            query=row[0] or "unknown",
            count=row[1],
            reason="zero results or no clicks"
        ))
    return failed_queries

async def get_query_reformulation_rate(db: AsyncSession) -> float:
    # A reformulation is same session_id AND different query AND previous query occurred within five minutes
    # Use SQL window functions (LAG) partitioned by session_id.
    query = """
    WITH query_lags AS (
        SELECT 
            session_id,
            normalized_query,
            timestamp,
            LAG(normalized_query) OVER (PARTITION BY session_id ORDER BY timestamp) as prev_query,
            LAG(timestamp) OVER (PARTITION BY session_id ORDER BY timestamp) as prev_timestamp
        FROM analytics_search_logs
    )
    SELECT 
        COUNT(*) as total_searches,
        SUM(CASE 
            WHEN prev_query IS NOT NULL 
                 AND normalized_query != prev_query 
                 AND EXTRACT(EPOCH FROM (timestamp - prev_timestamp)) <= 300 
            THEN 1 ELSE 0 END) as reformulations
    FROM query_lags
    """
    result = await db.execute(text(query))
    row = result.fetchone()
    if not row or row[0] == 0:
        return 0.0
    
    total_searches = row[0]
    reformulations = row[1] or 0
    return float(reformulations / total_searches)
