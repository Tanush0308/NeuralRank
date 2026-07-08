import yaml
from pathlib import Path
from typing import Dict, Any

from backend.core.config import PROJECT_ROOT
from backend.core.logger import logger
from backend.database.session import get_async_db, AsyncSessionLocal
from backend.analytics.repository import PostgresAnalyticsRepository
from backend.analytics.worker import AnalyticsWorker
from backend.analytics.interaction_logger import InteractionLogger
from backend.analytics.click_logger import ClickLogger
from backend.analytics.dwell_logger import DwellLogger
from backend.analytics.session_manager import SessionManager

class FeedbackService:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(FeedbackService, cls).__new__(cls)
            cls._instance._initialize()
        return cls._instance
        
    def _initialize(self):
        config_path = PROJECT_ROOT / "configs/analytics_config.yaml"
        try:
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        except Exception as e:
            logger.warning(f"Could not load analytics config, using defaults: {e}")
            self.config = {"enabled": True}
            
        self.enabled = self.config.get("enabled", True)
        
        # Initialize dependencies
        self.repository = PostgresAnalyticsRepository(async_session_factory=AsyncSessionLocal)
        self.worker = AnalyticsWorker(self.repository, self.config)
        
    def start(self):
        if self.enabled:
            self.worker.start()
            
    async def stop(self):
        if self.enabled:
            await self.worker.stop()

    def log_search(self, request_data: Dict[str, Any]):
        if not self.enabled:
            return
            
        formatted_data = InteractionLogger.format_search_event(request_data)
        
        # Enqueue the event
        self.worker.enqueue({
            "type": "search",
            "data": formatted_data
        })
        logger.info("Search Logged (Queued)")

    def log_click(self, request_data: Dict[str, Any]):
        if not self.enabled:
            return
            
        formatted_data = ClickLogger.format_click_event(request_data)
        
        self.worker.enqueue({
            "type": "click",
            "data": formatted_data
        })
        logger.info("Click Logged (Queued)")

    def log_dwell(self, request_data: Dict[str, Any]):
        if not self.enabled:
            return
            
        formatted_data = DwellLogger.format_dwell_event(request_data)
        
        self.worker.enqueue({
            "type": "dwell",
            "data": formatted_data
        })
        logger.info("Dwell Logged (Queued)")

    def log_session_start(self, request_data: Dict[str, Any]):
        if not self.enabled:
            return
            
        formatted_data = SessionManager.format_session_start(request_data)
        
        self.worker.enqueue({
            "type": "session_start",
            "data": formatted_data
        })
        logger.info("Session Started (Queued)")

    def log_session_end(self, session_id: str, session_end: Any = None):
        if not self.enabled:
            return
            
        if session_end is None:
            import datetime
            session_end = datetime.datetime.utcnow()
            
        self.worker.enqueue({
            "type": "session_end",
            "data": {
                "session_id": session_id,
                "session_end": session_end
            }
        })
        logger.info("Session Closed (Queued)")
