import datetime
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, text
from backend.analytics.models import SearchLog
from backend.analytics_engine.schemas import GPUHealth
from backend.analytics_engine.metrics import get_searches_per_minute

async def get_average_latency(db: AsyncSession) -> float:
    result = await db.execute(select(func.avg(SearchLog.latency_ms)))
    val = result.scalar()
    return float(val) if val is not None else 0.0

async def get_percentile_latency(db: AsyncSession, percentile: float = 0.95) -> float:
    query = text(f"SELECT percentile_cont({percentile}) WITHIN GROUP (ORDER BY latency_ms) FROM analytics_search_logs")
    result = await db.execute(query)
    val = result.scalar()
    return float(val) if val is not None else 0.0

async def get_maximum_latency(db: AsyncSession) -> float:
    result = await db.execute(select(func.max(SearchLog.latency_ms)))
    val = result.scalar()
    return float(val) if val is not None else 0.0

async def get_minimum_latency(db: AsyncSession) -> float:
    result = await db.execute(select(func.min(SearchLog.latency_ms)))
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

def get_gpu_metrics() -> GPUHealth:
    try:
        import torch
        if torch.cuda.is_available():
            device_id = torch.cuda.current_device()
            return GPUHealth(
                available=True,
                device=torch.cuda.get_device_name(device_id),
                memory_allocated_mb=int(torch.cuda.memory_allocated(device_id) / (1024 ** 2)),
                memory_reserved_mb=int(torch.cuda.memory_reserved(device_id) / (1024 ** 2))
            )
    except ImportError:
        pass
    
    return GPUHealth(available=False)
