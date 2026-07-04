import pytest
from backend.services.ranking_pipeline import RankingPipeline

class DummyRetriever:
    def search(self, query: str, top_k: int) -> list:
        return [
            {"id": 1, "text": "bm25 top 1", "bm25_score": 10.0},
            {"id": 2, "text": "bm25 top 2", "bm25_score": 5.0}
        ][:top_k]

class DummyReranker:
    def rerank(self, query: str, candidates: list, top_k: int) -> list:
        # Reverse the order to simulate reranking changes
        reranked = candidates[::-1]
        for c in reranked:
            c["neural_score"] = 0.99
        return reranked[:top_k]

class FailingReranker:
    def rerank(self, query: str, candidates: list, top_k: int) -> list:
        raise Exception("CUDA Out of Memory")

@pytest.fixture
def pipeline_with_neural():
    return RankingPipeline(retriever=DummyRetriever(), reranker=DummyReranker())

@pytest.fixture
def pipeline_failing_neural():
    return RankingPipeline(retriever=DummyRetriever(), reranker=FailingReranker())

def test_pipeline_bm25_mode(pipeline_with_neural):
    results = pipeline_with_neural.search("query", ranking_mode="bm25", retrieval_k=2, final_k=2)
    assert len(results) == 2
    assert results[0]["id"] == 1
    assert "neural_score" not in results[0]

def test_pipeline_hybrid_mode(pipeline_with_neural):
    results = pipeline_with_neural.search("query", ranking_mode="hybrid", retrieval_k=2, final_k=2)
    assert len(results) == 2
    assert results[0]["id"] == 2  # Order should be reversed by dummy reranker
    assert "neural_score" in results[0]

def test_pipeline_fallback(pipeline_failing_neural):
    # Should fall back to BM25 results if neural ranking fails
    results = pipeline_failing_neural.search("query", ranking_mode="hybrid", retrieval_k=2, final_k=2)
    assert len(results) == 2
    assert results[0]["id"] == 1  # Should be original BM25 order
    assert "neural_score" not in results[0]
