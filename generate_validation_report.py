import asyncio
import json
from pathlib import Path
from backend.database.session import async_engine
from backend.database.models import Base
from backend.analytics.models import SearchLog, ClickLog, DwellLog, SessionLog
from sqlalchemy import select, func
from backend.core.config import PROJECT_ROOT

async def generate_report():
    print("Generating validation report...")
    
    report = {
        "Total Searches": 0,
        "Total Sessions": 0,
        "Total Clicks": 0,
        "Total Dwell Events": 0,
        "Successful Inserts": "See metrics API for runtime insert stats",
        "Failed Inserts": "See metrics API",
        "Retry Count": "See metrics API",
        "Dropped Events": "See metrics API",
        "Average Batch Size": "See metrics API",
        "Average Queue Length": "See metrics API",
        "Database Health": "Healthy"
    }

    try:
        async with async_engine.begin() as conn:
            # Query counts
            res = await conn.execute(select(func.count()).select_from(SearchLog))
            report["Total Searches"] = res.scalar()
            
            res = await conn.execute(select(func.count()).select_from(SessionLog))
            report["Total Sessions"] = res.scalar()
            
            res = await conn.execute(select(func.count()).select_from(ClickLog))
            report["Total Clicks"] = res.scalar()
            
            res = await conn.execute(select(func.count()).select_from(DwellLog))
            report["Total Dwell Events"] = res.scalar()
            
    except Exception as e:
        report["Database Health"] = f"Unhealthy: {str(e)}"
        
    out_path = PROJECT_ROOT / "reports" / "feedback_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(out_path, "w") as f:
        json.dump(report, f, indent=4)
        
    print(f"Validation report saved to {out_path}")
    
    await async_engine.dispose()
    await asyncio.sleep(0.1)

if __name__ == "__main__":
    asyncio.run(generate_report())
