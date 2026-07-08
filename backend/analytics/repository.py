import abc
from typing import List, Dict, Any
from sqlalchemy.ext.asyncio import AsyncSession
from backend.analytics.models import SearchLog, SearchResult, ClickLog, DwellLog, SessionLog
from backend.core.logger import logger
import traceback

class AnalyticsRepository(abc.ABC):
    @abc.abstractmethod
    async def insert_search_event(self, search_log: Dict[str, Any], results: List[Dict[str, Any]]) -> bool:
        pass
        
    @abc.abstractmethod
    async def insert_click_event(self, click_log: Dict[str, Any]) -> bool:
        pass
        
    @abc.abstractmethod
    async def insert_dwell_event(self, dwell_log: Dict[str, Any]) -> bool:
        pass
        
    @abc.abstractmethod
    async def insert_session_event(self, session_log: Dict[str, Any]) -> bool:
        pass

    @abc.abstractmethod
    async def update_session_end(self, session_id: str, end_time: Any) -> bool:
        pass


class PostgresAnalyticsRepository(AnalyticsRepository):
    def __init__(self, async_session_factory):
        self.async_session_factory = async_session_factory

    async def insert_search_event(self, search_log: Dict[str, Any], results: List[Dict[str, Any]]) -> bool:
        try:
            async with self.async_session_factory() as session:
                log_entry = SearchLog(**search_log)
                session.add(log_entry)
                
                for r in results:
                    result_entry = SearchResult(**r)
                    session.add(result_entry)
                    
                await session.commit()
                return True
        except Exception as e:
            logger.warning(f"PostgresAnalyticsRepository insert_search_event failed: {e}")
            return False

    async def insert_click_event(self, click_log: Dict[str, Any]) -> bool:
        try:
            async with self.async_session_factory() as session:
                log_entry = ClickLog(**click_log)
                session.add(log_entry)
                await session.commit()
                return True
        except Exception as e:
            logger.warning(f"PostgresAnalyticsRepository insert_click_event failed: {e}")
            return False

    async def insert_dwell_event(self, dwell_log: Dict[str, Any]) -> bool:
        try:
            async with self.async_session_factory() as session:
                log_entry = DwellLog(**dwell_log)
                session.add(log_entry)
                await session.commit()
                return True
        except Exception as e:
            logger.warning(f"PostgresAnalyticsRepository insert_dwell_event failed: {e}")
            return False

    async def insert_session_event(self, session_log: Dict[str, Any]) -> bool:
        try:
            async with self.async_session_factory() as session:
                log_entry = SessionLog(**session_log)
                session.add(log_entry)
                await session.commit()
                return True
        except Exception as e:
            logger.warning(f"PostgresAnalyticsRepository insert_session_event failed: {e}")
            return False

    async def update_session_end(self, session_id: str, end_time: Any) -> bool:
        try:
            from sqlalchemy import update
            async with self.async_session_factory() as session:
                stmt = (
                    update(SessionLog)
                    .where(SessionLog.session_id == session_id)
                    .values(session_end=end_time)
                )
                await session.execute(stmt)
                await session.commit()
                return True
        except Exception as e:
            logger.warning(f"PostgresAnalyticsRepository update_session_end failed: {e}")
            return False

    async def insert_batch(self, events: List[Dict[str, Any]]) -> bool:
        """
        Generic batch inserter mapping event types to inserts to allow
        the worker to commit everything in one transaction if possible.
        """
        try:
            async with self.async_session_factory() as session:
                try:
                    for event in events:
                        event_type = event.get("type")
                        data = event.get("data")
                        
                        if event_type == "search":
                            log_entry = SearchLog(**data["search_log"])
                            session.add(log_entry)
                            for r in data["results"]:
                                session.add(SearchResult(**r))
                                
                        elif event_type == "click":
                            session.add(ClickLog(**data))
                            
                        elif event_type == "dwell":
                            session.add(DwellLog(**data))
                            
                        elif event_type == "session_start":
                            session.add(SessionLog(**data))
                            
                        elif event_type == "session_end":
                            from sqlalchemy import update
                            stmt = (
                                update(SessionLog)
                                .where(SessionLog.session_id == data["session_id"])
                                .values(session_end=data["session_end"])
                            )
                            await session.execute(stmt)
                            
                    await session.commit()
                    return True
                except Exception as e:
                    await session.rollback()
                    raise e
        except Exception as e:
            logger.warning(f"PostgresAnalyticsRepository insert_batch failed: {e}")
            return False
