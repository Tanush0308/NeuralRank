import asyncio
from backend.database.session import async_engine
from backend.database.models import Base
# Make sure analytics models are imported so they are registered with Base
import backend.analytics.models

async def init_db():
    print("Creating analytics tables in PostgreSQL...")
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("Tables created successfully.")

if __name__ == "__main__":
    asyncio.run(init_db())
