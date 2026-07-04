from backend.retrieval.bm25 import BM25Retriever
from backend.core.logger import logger

class HardNegativeSampler:
    def __init__(self, retriever: BM25Retriever = None):
        self.retriever = retriever or BM25Retriever()

    def generate_bm25_hard_negatives(self, query: str, positive_doc_id: str, pool_size: int = 50, start_rank: int = 5, end_rank: int = 30) -> list[str]:
        """
        Retrieves top BM25 documents for a query.
        Removes the positive document, then samples from a specific rank window
        to ensure negatives are hard but not too confusing.
        """
        candidates = self.retriever.search(query, top_k=pool_size)
        
        # Remove positive document
        filtered_candidates = [c["text"] for c in candidates if str(c["doc_id"]) != str(positive_doc_id)]
        
        # Apply rank window to avoid ranks 1-4 (too confusing/false negatives) and ranks > 30 (too easy)
        windowed_candidates = filtered_candidates[start_rank:end_rank]
        
        return windowed_candidates

class CrossEncoderHardNegativeMiner:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", batch_size: int = 64):
        from sentence_transformers import CrossEncoder
        import torch
        logger.info(f"Loading CrossEncoderHardNegativeMiner with {model_name}")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CrossEncoder(model_name, device=self.device)
        self.batch_size = batch_size
        
    def mine_negatives(self, query: str, candidates: list[str], top_k: int = 1) -> list[str]:
        """
        Scores a pool of candidates against the query using the CrossEncoder.
        Returns the top K highest scoring documents.
        """
        if not candidates:
            return []
            
        # Batch inference
        pairs = [[query, doc] for doc in candidates]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        
        # Sort candidates by score descending
        scored_candidates = list(zip(candidates, scores))
        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        
        # Return top K highest scoring candidates
        return [c[0] for c in scored_candidates[:top_k]]
