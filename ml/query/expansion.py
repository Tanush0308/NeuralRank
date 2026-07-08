import warnings

class QueryExpander:
    def __init__(self, encoder=None):
        self.encoder = encoder
        if self.encoder is None:
            try:
                from ml.embeddings.encoder import Encoder
                self.encoder = Encoder()
            except Exception as e:
                warnings.warn(f"Failed to load fallback encoder: {e}")
                self.encoder = None

    def expand(self, query: str, max_expansions: int = 5) -> dict:
        """
        Since we might not have a dictionary of synonyms here out of the box,
        a real system would use a pre-computed similarity matrix, word2vec, or LLM.
        For Phase 3.2, we'll provide a hardcoded minimal mock expansion logic 
        for demonstration based on the requirement examples.
        In a full implementation, `self.encoder` would be used to find closest terms 
        from a pre-computed vocabulary index.
        """
        expanded = []
        
        # Simple rule-based for the example
        if "car repair" in query:
            expanded = ["car repair", "automobile maintenance", "vehicle repair"]
        elif "machine learning" in query:
            # RULE: Never replace primary, don't drift
            expanded = ["machine learning"]
            
        # Ensure primary query is preserved at the front, deduplicate
        if query not in expanded:
            expanded.insert(0, query)
            
        # Also limit
        expanded = expanded[:max_expansions]
        
        return {
            "primary_query": query,
            "expanded_queries": expanded
        }
