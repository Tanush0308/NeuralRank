from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class SearchRequest(BaseModel):
    query: str
    use_ltr: bool = True
    use_query_intelligence: bool = True

class SearchResultItem(BaseModel):
    doc_id: str
    title: Optional[str] = None
    text: str
    bm25_score: Optional[float] = None
    vector_score: Optional[float] = None
    neural_score: Optional[float] = None
    ltr_score: Optional[float] = None
    hybrid_rank: Optional[int] = None

class SearchResponse(BaseModel):
    results: List[SearchResultItem]
    latency_ms: int
    cache_hit: bool
    pipeline: str
    query_analysis: Dict[str, Any] = {}
    trace: Dict[str, int] = {}

class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    gpu_available: bool
    gpu_count: int
