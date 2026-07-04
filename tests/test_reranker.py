import pytest
from ml.ranking.neural_ranker import NeuralRanker
from ml.ranking.reranker import SearchReranker

class DummyNeuralRanker:
    def __init__(self):
        self.batch_size = 32
        
    def batch_score(self, query: str, documents: list[str]) -> list[float]:
        # Dummy scoring based on length of document (for test determinism)
        return [float(len(doc)) for doc in documents]

@pytest.fixture
def reranker():
    dummy_ranker = DummyNeuralRanker()
    return SearchReranker(neural_ranker=dummy_ranker)

def test_reranker_sorting(reranker):
    query = "test"
    candidates = [
        {"id": 1, "text": "short", "bm25_score": 10.0},
        {"id": 2, "text": "longest text here", "bm25_score": 5.0},
        {"id": 3, "text": "medium size", "bm25_score": 15.0}
    ]
    
    results = reranker.rerank(query, candidates, top_k=2)
    
    # top_k should be respected
    assert len(results) == 2
    
    # Should be sorted descending by neural_score (which is document length here)
    # Longest text (id 2) should be first, then medium (id 3)
    assert results[0]["id"] == 2
    assert results[1]["id"] == 3
    
    # neural_score should be attached
    assert "neural_score" in results[0]
    assert results[0]["neural_score"] == float(len("longest text here"))
