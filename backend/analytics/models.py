import datetime
from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, JSON
from sqlalchemy.dialects.postgresql import JSONB
from backend.database.models import Base

# SQLAlchemy attempts to use JSONB if on postgres, but we can just use JSON for compatibility
# though Postgres-specific optimizations like JSONB are good, we will use JSON for general SQLAlchemy compat.

class SearchLog(Base):
    __tablename__ = "analytics_search_logs"

    search_id = Column(String, primary_key=True, index=True)
    event_id = Column(String, unique=True, index=True)
    session_id = Column(String, index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow, index=True)
    
    # Query Data
    original_query = Column(String)
    normalized_query = Column(String)
    expanded_query = Column(String)
    intent = Column(String)
    difficulty = Column(String)
    query_confidence = Column(Float)
    
    # Engine Metadata
    ranking_mode = Column(String)
    model_version = Column(String)
    pipeline_version = Column(String)
    schema_version = Column(String)
    onnx_enabled = Column(Boolean)
    cache_hit = Column(Boolean)
    
    # Latencies
    latency_ms = Column(Float)
    retrieval_latency = Column(Float)
    reranking_latency = Column(Float)
    ltr_latency = Column(Float)
    query_processing_latency = Column(Float)
    cache_latency = Column(Float)
    total_latency = Column(Float)
    
    result_count = Column(Integer)
    query_features = Column(JSON)


class SearchResult(Base):
    __tablename__ = "analytics_search_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    search_id = Column(String, index=True)
    document_id = Column(String, index=True)
    rank = Column(Integer)
    
    # Scores
    bm25_score = Column(Float)
    vector_score = Column(Float)
    cross_encoder_score = Column(Float)
    ltr_score = Column(Float)
    
    shown = Column(Boolean, default=True)


class ClickLog(Base):
    __tablename__ = "analytics_click_logs"

    click_id = Column(String, primary_key=True, index=True)
    event_id = Column(String, unique=True, index=True)
    search_id = Column(String, index=True)
    document_id = Column(String, index=True)
    clicked_rank = Column(Integer)
    click_timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    time_after_search_ms = Column(Float)
    session_id = Column(String, index=True)


class DwellLog(Base):
    __tablename__ = "analytics_dwell_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    click_id = Column(String, unique=True, index=True)
    dwell_seconds = Column(Float)
    reading_category = Column(String)
    bounce = Column(Boolean)
    completed_read = Column(Boolean)
    exit_timestamp = Column(DateTime, default=datetime.datetime.utcnow)


class SessionLog(Base):
    __tablename__ = "analytics_session_logs"

    session_id = Column(String, primary_key=True, index=True)
    session_start = Column(DateTime, default=datetime.datetime.utcnow)
    session_end = Column(DateTime, nullable=True)
    
    search_count = Column(Integer, default=0)
    click_count = Column(Integer, default=0)
    
    # Client info
    device = Column(String)
    browser = Column(String)
    client = Column(String)
    country = Column(String)
    ip_hash = Column(String)
