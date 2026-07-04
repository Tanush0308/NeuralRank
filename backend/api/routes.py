from fastapi import APIRouter, BackgroundTasks, Depends
from pydantic import BaseModel
import uuid
import json
import numpy as np
from typing import Dict

from backend.retrieval.hybrid_search import HybridSearchEngine
from backend.retrieval.bm25 import BM25Retriever
from backend.retrieval.vector_search import VectorRetriever
from backend.core.logger import logger
from backend.core.config import settings, PROJECT_ROOT

router = APIRouter()
search_engine = HybridSearchEngine()

# In-memory status for indexing jobs
indexing_jobs: Dict[str, dict] = {}

class SearchQuery(BaseModel):
    query: str

@router.post("/search")
async def search(query: SearchQuery):
    logger.info(f"Search request for: {query.query}")
    results = search_engine.search(query.query)
    return results

def run_indexing(job_id: str):
    try:
        bm25_retriever = BM25Retriever()
        vector_retriever = VectorRetriever()
        
        # 1. Setup indices
        bm25_retriever.create_index()
        vector_retriever.create_collection()
        
        # 2. Load data
        DATA_DIR = PROJECT_ROOT / "data"
        passages_file = DATA_DIR / "processed" / "passages.jsonl"
        cache_file = DATA_DIR / "cache" / "embeddings.npy"
        
        total_docs = settings.dataset_passages
        indexing_jobs[job_id]["total"] = total_docs
        
        documents = []
        doc_ids = []
        texts = []
        
        with open(passages_file, 'r') as f:
            for line in f:
                record = json.loads(line)
                documents.append(record)
                doc_ids.append(record["doc_id"])
                texts.append(record["title"] + " " + record["text"])
                
        # Index BM25
        logger.info("Indexing BM25...")
        bm25_retriever.index_documents(documents)
        
        # Index Vector
        if cache_file.exists():
            logger.info("Loading embeddings from cache...")
            embeddings = np.load(cache_file)
            logger.info("Indexing Qdrant...")
            vector_retriever.index_documents(doc_ids, texts, embeddings)
        else:
            logger.warning("Embeddings cache not found. Please run batch_encoder.py first.")
            
        indexing_jobs[job_id]["processed"] = total_docs
        indexing_jobs[job_id]["status"] = "completed"
        logger.info("Indexing completed.")
        
    except Exception as e:
        logger.error(f"Indexing failed: {e}")
        indexing_jobs[job_id]["status"] = "failed"
        indexing_jobs[job_id]["error"] = str(e)

@router.post("/index")
async def index_data(background_tasks: BackgroundTasks):
    job_id = str(uuid.uuid4())
    indexing_jobs[job_id] = {"status": "indexing_started", "processed": 0, "total": 0}
    
    background_tasks.add_task(run_indexing, job_id)
    
    return {
        "status": "indexing_started",
        "job_id": job_id
    }

@router.get("/index/status/{job_id}")
async def get_index_status(job_id: str):
    if job_id not in indexing_jobs:
        return {"error": "Job not found"}
    return indexing_jobs[job_id]

@router.get("/stats")
async def get_stats():
    return {
        "documents": settings.dataset_passages,
        "embedding_model": settings.embedding_model,
        "dimension": settings.embedding_dimension,
        "retriever": "BM25 + Dense + RRF"
    }
