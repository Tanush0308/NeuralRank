from backend.retrieval.bm25 import BM25Retriever
from ml.ranking.reranker import SearchReranker
from backend.core.logger import logger

class RankingPipeline:
    def __init__(self, retriever: BM25Retriever, reranker: SearchReranker = None):
        self.retriever = retriever
        self.reranker = reranker

    def search(self, query: str, ranking_mode: str, retrieval_k: int = 100, final_k: int = 10) -> list[dict]:
        logger.info(f"Ranking Pipeline search started. Mode: {ranking_mode}")
        
        # 1. Candidate Retrieval (BM25)
        try:
            candidates = self.retriever.search(query, top_k=retrieval_k)
            logger.info(f"BM25 candidates retrieved: {len(candidates)}")
        except Exception as e:
            logger.error(f"BM25 retrieval failed: {e}")
            return []
            
        if not candidates:
            return []
            
        # 2. Check ranking mode
        if ranking_mode == "bm25":
            return candidates[:final_k]
            
        elif ranking_mode == "hybrid":
            if self.reranker is None:
                logger.warning("Neural ranking unavailable. Falling back to BM25.")
                return candidates[:final_k]
                
            # Neural reranking
            try:
                results = self.reranker.rerank(query, candidates, top_k=final_k)
                return results
            except Exception as e:
                logger.warning("Neural ranking failed. Returning BM25 fallback.")
                return candidates[:final_k]
                
        else:
            logger.warning(f"Unknown ranking mode: {ranking_mode}. Falling back to BM25.")
            return candidates[:final_k]
