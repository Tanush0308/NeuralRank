import time
import asyncio
from typing import List, Dict, Any

from backend.retrieval.hybrid_search import HybridSearchEngine
from backend.core.config import settings
from backend.core.logger import logger

class AsyncHybridRetriever(HybridSearchEngine):
    """
    Extends HybridSearchEngine with asynchronous parallel retrieval.
    Executes BM25 and Vector search concurrently to reduce latency.
    """
    
    async def async_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        try:
            start_time = time.time()

            # Execute BM25 and Vector search concurrently in thread pool
            bm25_task = asyncio.to_thread(self.bm25_retriever.search, query, top_k=settings.bm25_top_k)
            vector_task = asyncio.to_thread(self.vector_retriever.search, query, top_k=settings.vector_top_k)
            
            # Wait for both to complete
            bm25_results, vector_results = await asyncio.gather(bm25_task, vector_task)
            
            # Fuse results synchronously
            results = self.reciprocal_rank_fusion(bm25_results, vector_results)
            results = results[:top_k]

            latency_ms = (time.time() - start_time) * 1000
            logger.debug(f"Async Hybrid retrieval completed in {latency_ms:.2f}ms")
            
            return results
            
        except Exception as e:
            logger.error(f"Async Hybrid search failed: {e}")
            return []
