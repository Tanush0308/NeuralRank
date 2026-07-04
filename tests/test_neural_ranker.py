import pytest
from ml.ranking.neural_ranker import NeuralRanker

@pytest.fixture(scope="module")
def ranker():
    return NeuralRanker(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        device="cpu",
        batch_size=2,
        max_length=512
    )

def test_neural_ranker_scoring(ranker):
    query = "python programming"
    doc_relevant = "Python is a high-level, interpreted, general-purpose programming language. Its design philosophy emphasizes code readability."
    doc_irrelevant = "This is a great cooking recipe for chocolate cake. Mix flour, sugar, and cocoa powder."

    score_relevant = ranker.score(query, doc_relevant)
    score_irrelevant = ranker.score(query, doc_irrelevant)
    
    # Verify relevant document gets higher score
    assert score_relevant > score_irrelevant

def test_neural_ranker_batch_scoring(ranker):
    query = "python programming"
    documents = [
        "Python is a high-level programming language.",
        "A recipe for cooking chocolate cake.",
        "Learn how to code in Python."
    ]
    
    scores = ranker.batch_score(query, documents)
    
    assert len(scores) == 3
    # Python docs should score higher than cooking recipe
    assert scores[0] > scores[1]
    assert scores[2] > scores[1]
