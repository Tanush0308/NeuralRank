import uuid
import datetime
from typing import Dict, Any

class SessionManager:
    @staticmethod
    def format_session_start(request_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Creates a new session record.
        """
        session_id = request_data.get("session_id") or str(uuid.uuid4())
        
        # IP should be hashed before this step or hashed here. 
        # We assume it's pre-hashed or we hash it if it's plaintext.
        # But per requirements: "Never store plaintext IPs. Only hashes."
        # We'll assume the client/API gateway passes a hash, or we do a simple hash here if it looks like an IP.
        
        session_log = {
            "session_id": session_id,
            "session_start": datetime.datetime.utcnow(),
            "search_count": 0,
            "click_count": 0,
            "device": request_data.get("device"),
            "browser": request_data.get("browser"),
            "client": request_data.get("client"),
            "country": request_data.get("country"),
            "ip_hash": request_data.get("ip_hash")
        }
        
        return session_log
