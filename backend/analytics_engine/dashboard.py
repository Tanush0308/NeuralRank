import asyncio
import logging
from sqlalchemy.ext.asyncio import AsyncSession
from backend.analytics_engine.schemas import AnalyticsDashboard, SearchOverview, SearchQuality, PerformanceMetrics, SystemHealth, PopularContent
from backend.analytics_engine import metrics
from backend.analytics_engine import quality
from backend.analytics_engine import performance
from backend.analytics_engine import aggregations
import time

logger = logging.getLogger(__name__)

class DashboardService:
    @staticmethod
    async def generate_dashboard(db: AsyncSession) -> AnalyticsDashboard:
        start_time = time.time()
        logger.info("Dashboard generation started")
        
        try:
            # Metrics
            t0 = time.time()
            total_searches = await metrics.get_total_searches(db)
            searches_today = await metrics.get_searches_today(db)
            searches_last_7_days = await metrics.get_searches_last_7_days(db)
            unique_queries = await metrics.get_unique_queries(db)
            unique_sessions = await metrics.get_unique_sessions(db)
            searches_per_minute = await metrics.get_searches_per_minute(db)
            logger.info(f"Metrics collected ({int((time.time() - t0)*1000)} ms)")
            
            # Quality
            t0 = time.time()
            ctr = await quality.get_ctr(db)
            average_click_position = await quality.get_average_click_position(db)
            average_dwell_time = await quality.get_average_dwell_time(db)
            zero_result_rate = await quality.get_zero_result_rate(db)
            reformulation_rate = await quality.get_query_reformulation_rate(db)
            logger.info(f"Search Quality collected ({int((time.time() - t0)*1000)} ms)")
            
            # Performance
            t0 = time.time()
            average_latency = await performance.get_average_latency(db)
            p95_latency = await performance.get_percentile_latency(db, 0.95)
            maximum_latency = await performance.get_maximum_latency(db)
            minimum_latency = await performance.get_minimum_latency(db)
            cache_hit_rate = await performance.get_cache_hit_rate(db)
            gpu_health = performance.get_gpu_metrics()
            logger.info(f"Performance collected ({int((time.time() - t0)*1000)} ms)")
            
            # Aggregations
            t0 = time.time()
            top_queries = await aggregations.get_top_queries(db)
            trending_queries = await aggregations.get_trending_queries(db)
            popular_documents = await aggregations.get_popular_documents(db)
            logger.info(f"Popularity analytics collected ({int((time.time() - t0)*1000)} ms)")

            dashboard = AnalyticsDashboard(
                overview=SearchOverview(
                    total_searches=total_searches,
                    searches_today=searches_today,
                    searches_last_7_days=searches_last_7_days,
                    unique_queries=unique_queries,
                    unique_sessions=unique_sessions
                ),
                search_quality=SearchQuality(
                    ctr=ctr,
                    average_click_position=average_click_position,
                    average_dwell_time=average_dwell_time,
                    zero_result_rate=zero_result_rate,
                    reformulation_rate=reformulation_rate
                ),
                performance=PerformanceMetrics(
                    average_latency=average_latency,
                    p95_latency=p95_latency,
                    maximum_latency=maximum_latency,
                    minimum_latency=minimum_latency,
                    searches_per_minute=searches_per_minute,
                    cache_hit_rate=cache_hit_rate,
                    cache_miss_rate=1.0 - cache_hit_rate if cache_hit_rate > 0 else 0.0
                ),
                popular_content=PopularContent(
                    top_queries=top_queries,
                    trending_queries=trending_queries,
                    popular_documents=popular_documents
                ),
                system_health=SystemHealth(
                    database="healthy",
                    redis="healthy",
                    elasticsearch="healthy",
                    qdrant="healthy",
                    gpu="healthy" if gpu_health.available else "unavailable"
                )
            )
            
            logger.info(f"Dashboard generated successfully ({int((time.time() - start_time)*1000)} ms)")
            return dashboard
            
        except Exception as e:
            logger.error(f"Dashboard generation failed: {str(e)}", exc_info=True)
            raise
