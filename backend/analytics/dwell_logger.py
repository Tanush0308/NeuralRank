import datetime
from typing import Dict, Any

class DwellLogger:
    @staticmethod
    def classify_dwell(seconds: float) -> str:
        if seconds < 5:
            return "Bounce"
        elif 5 <= seconds <= 30:
            return "Quick Read"
        elif 30 < seconds <= 120:
            return "Good Engagement"
        else:
            return "Deep Read"

    @staticmethod
    def format_dwell_event(request_data: Dict[str, Any]) -> Dict[str, Any]:
        seconds = request_data.get("dwell_seconds", 0.0)
        category = DwellLogger.classify_dwell(seconds)
        
        bounce = category == "Bounce"
        completed_read = category in ["Good Engagement", "Deep Read"]
        
        dwell_log = {
            "click_id": request_data.get("click_id"),
            "dwell_seconds": seconds,
            "reading_category": category,
            "bounce": bounce,
            "completed_read": completed_read,
            "exit_timestamp": datetime.datetime.utcnow()
        }
        
        return dwell_log
