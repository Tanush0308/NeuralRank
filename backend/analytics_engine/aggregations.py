import datetime
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, text
from backend.analytics_engine.schemas import PopularQuery, TrendingQuery, PopularDocument
from typing import List

async def get_top_queries(db: AsyncSession) -> List[PopularQuery]:
    query = """
    SELECT normalized_query, COUNT(search_id) as count
    FROM analytics_search_logs
    GROUP BY normalized_query
    ORDER BY count DESC
    LIMIT 20
    """
    result = await db.execute(text(query))
    rows = result.fetchall()
    
    return [PopularQuery(query=row[0] or "unknown", count=row[1]) for row in rows]

async def get_trending_queries(db: AsyncSession) -> List[TrendingQuery]:
    # SQLite does not support NOW() or INTERVAL out of the box in the same way, but Postgres does.
    # Since we use postgres as per prompt, this query works.
    query = """
    WITH 
    last_24h AS (
        SELECT normalized_query, COUNT(search_id) as c1
        FROM analytics_search_logs
        WHERE timestamp >= NOW() - INTERVAL '24 HOURS'
        GROUP BY normalized_query
    ),
    prev_24h AS (
        SELECT normalized_query, COUNT(search_id) as c2
        FROM analytics_search_logs
        WHERE timestamp >= NOW() - INTERVAL '48 HOURS'
          AND timestamp < NOW() - INTERVAL '24 HOURS'
        GROUP BY normalized_query
    )
    SELECT l.normalized_query, l.c1, COALESCE(p.c2, 0) as c2
    FROM last_24h l
    LEFT JOIN prev_24h p ON l.normalized_query = p.normalized_query
    ORDER BY l.c1 DESC
    LIMIT 20
    """
    result = await db.execute(text(query))
    rows = result.fetchall()
    
    trending = []
    for row in rows:
        q = row[0] or "unknown"
        c1 = row[1]
        c2 = row[2]
        if c2 == 0:
            growth = 100.0 if c1 > 0 else 0.0
        else:
            growth = float(((c1 - c2) / c2) * 100.0)
        trending.append(TrendingQuery(query=q, growth_percentage=growth))
        
    return trending

async def get_popular_documents(db: AsyncSession) -> List[PopularDocument]:
    query = """
    SELECT document_id, COUNT(click_id) as count
    FROM analytics_click_logs
    GROUP BY document_id
    ORDER BY count DESC
    LIMIT 20
    """
    result = await db.execute(text(query))
    rows = result.fetchall()
    
    return [PopularDocument(document_id=row[0], clicks=row[1]) for row in rows]
