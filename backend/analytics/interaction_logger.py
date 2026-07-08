import uuid
import datetime
from typing import Dict, Any, List

class InteractionLogger:
    @staticmethod
    def format_search_event(request_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Formats search metadata into the schema-compliant dictionary.
        Returns a dictionary for SearchLog and a list of dictionaries for SearchResult.
        """
        event_id = str(uuid.uuid4())
        search_id = request_data.get("search_id", str(uuid.uuid4()))
        
        search_log = {
            "search_id": search_id,
            "event_id": event_id,
            "session_id": request_data.get("session_id"),
            "timestamp": datetime.datetime.utcnow(),
            
            "original_query": request_data.get("original_query"),
            "normalized_query": request_data.get("normalized_query"),
            "expanded_query": request_data.get("expanded_query"),
            "intent": request_data.get("intent"),
            "difficulty": request_data.get("difficulty"),
            "query_confidence": request_data.get("query_confidence"),
            
            "ranking_mode": request_data.get("ranking_mode"),
            "model_version": request_data.get("model_version"),
            "pipeline_version": request_data.get("pipeline_version", "3.4.1"),
            "schema_version": request_data.get("schema_version", "1.0"),
            "onnx_enabled": request_data.get("onnx_enabled"),
            "cache_hit": request_data.get("cache_hit", False),
            
            "latency_ms": request_data.get("latency_ms"),
            "retrieval_latency": request_data.get("retrieval_latency"),
            "reranking_latency": request_data.get("reranking_latency"),
            "ltr_latency": request_data.get("ltr_latency"),
            "query_processing_latency": request_data.get("query_processing_latency"),
            "cache_latency": request_data.get("cache_latency"),
            "total_latency": request_data.get("total_latency"),
            
            "result_count": request_data.get("result_count", 0),
            "query_features": request_data.get("query_features")
        }
        
        results_list = []
        raw_results = request_data.get("results", [])
        for r in raw_results:
            results_list.append({
                "search_id": search_id,
                "document_id": r.get("document_id"),
                "rank": r.get("rank"),
                "bm25_score": r.get("bm25_score"),
                "vector_score": r.get("vector_score"),
                "cross_encoder_score": r.get("cross_encoder_score"),
                "ltr_score": r.get("ltr_score"),
                "shown": r.get("shown", True)
            })
            
        return {
            "search_log": search_log,
            "results": results_list
        }
