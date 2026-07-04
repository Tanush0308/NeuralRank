from sqlalchemy import Column, Integer, String, Text, DateTime, Float
from sqlalchemy.orm import declarative_base
import datetime

Base = declarative_base()

class Document(Base):
    __tablename__ = "documents"
    
    doc_id = Column(String, primary_key=True, index=True)
    title = Column(Text)
    text = Column(Text)
    embedding_id = Column(String)
    token_count = Column(Integer)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

class Query(Base):
    __tablename__ = "queries"
    
    query_id = Column(String, primary_key=True, index=True)
    query_text = Column(Text)

class Qrel(Base):
    __tablename__ = "qrels"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    query_id = Column(String, index=True)
    doc_id = Column(String, index=True)
    relevance_score = Column(Float)

class SearchLog(Base):
    __tablename__ = "search_logs"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    query = Column(Text)
    latency_ms = Column(Float)
    retriever_used = Column(String)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
