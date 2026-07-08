import uuid
import datetime
from typing import Dict, Any

class ClickLogger:
    @staticmethod
    def format_click_event(request_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Formats a click event. Time after search can be passed in or defaults to 0 if unknown.
        """
        event_id = str(uuid.uuid4())
        click_id = request_data.get("click_id") or str(uuid.uuid4())
        
        click_log = {
            "click_id": click_id,
            "event_id": event_id,
            "search_id": request_data.get("search_id"),
            "document_id": request_data.get("document_id"),
            "clicked_rank": request_data.get("clicked_rank"),
            "click_timestamp": datetime.datetime.utcnow(),
            # time_after_search_ms would typically be computed on the client and passed in.
            "time_after_search_ms": request_data.get("time_after_search_ms", 0.0),
            "session_id": request_data.get("session_id")
        }
        
        return click_log
