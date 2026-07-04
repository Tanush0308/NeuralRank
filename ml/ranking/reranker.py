from ml.ranking.neural_ranker import NeuralRanker
from backend.core.logger import logger
import time

class SearchReranker:
    def __init__(self, neural_ranker: NeuralRanker):
        self.ranker = neural_ranker

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        """
        Reranks a list of candidate documents using the NeuralRanker.
        Returns the top_k sorted by neural_score descending.
        """
        if not candidates:
            return []

        logger.info(f"Neural reranking started. BM25 candidates: {len(candidates)}, Batch size: {self.ranker.batch_size}")
        start_time = time.time()
        
        # 1. Extract document text
        documents = [c.get("text", "") for c in candidates]
        
        # 2 & 3. Create query-document pairs and batch inference
        try:
            neural_scores = self.ranker.batch_score(query, documents)
        except Exception as e:
            logger.error(f"Inference failed during reranking: {e}")
            raise e
            
        # 4. Attach neural_score
        reranked = []
        for cand, score in zip(candidates, neural_scores):
            new_cand = cand.copy()
            new_cand["neural_score"] = float(score)
            reranked.append(new_cand)
            
        # 5. Sort descending by neural_score
        reranked.sort(key=lambda x: x["neural_score"], reverse=True)
        
        inference_time = (time.time() - start_time) * 1000
        logger.info(f"Neural inference: {inference_time:.2f}ms. Returned results: {min(len(reranked), top_k)}")
        
        return reranked[:top_k]
