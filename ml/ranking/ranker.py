class BaseRanker:
    """
    Base ranker interface for Phase 2 cross-encoder reranking.
    """
    def rerank(self, query: str, documents: list) -> list:
        """
        Takes a query and a list of documents and returns a reranked list.
        Currently a passthrough (Phase 1).
        
        Phase 2 will add: cross-encoder/ms-marco-MiniLM-L-6-v2
        """
        return documents
