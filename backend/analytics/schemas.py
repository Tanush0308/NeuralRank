from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

class SearchResultSchema(BaseModel):
    document_id: str
    rank: int
    bm25_score: Optional[float] = None
    vector_score: Optional[float] = None
    cross_encoder_score: Optional[float] = None
    ltr_score: Optional[float] = None
    shown: bool = True

class SearchFeedbackRequest(BaseModel):
    search_id: str
    session_id: Optional[str] = None
    original_query: str
    normalized_query: Optional[str] = None
    expanded_query: Optional[str] = None
    intent: Optional[str] = None
    difficulty: Optional[str] = None
    query_confidence: Optional[float] = None
    ranking_mode: Optional[str] = None
    model_version: Optional[str] = None
    pipeline_version: Optional[str] = "3.4.1"
    schema_version: Optional[str] = "1.0"
    onnx_enabled: Optional[bool] = None
    cache_hit: Optional[bool] = False
    
    latency_ms: Optional[float] = None
    retrieval_latency: Optional[float] = None
    reranking_latency: Optional[float] = None
    ltr_latency: Optional[float] = None
    query_processing_latency: Optional[float] = None
    cache_latency: Optional[float] = None
    total_latency: Optional[float] = None
    
    result_count: Optional[int] = 0
    query_features: Optional[Dict[str, Any]] = None
    
    results: List[SearchResultSchema] = Field(default_factory=list)

class ClickFeedbackRequest(BaseModel):
    search_id: str
    document_id: str
    clicked_rank: int
    session_id: Optional[str] = None
    click_id: Optional[str] = None
    
class DwellFeedbackRequest(BaseModel):
    click_id: str
    dwell_seconds: float

class SessionEndRequest(BaseModel):
    session_id: str
