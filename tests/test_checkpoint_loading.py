import pytest
from ml.ranking.neural_ranker import NeuralRanker

def test_fallback_to_huggingface_if_missing():
    # If model_source is local but path is missing, it should fallback
    ranker = NeuralRanker(
        model_name="non_existent_path",
        device="cpu",
        model_source="local"
    )
    # The ranker initialization shouldn't crash, and model_name should have fallen back
    assert ranker.model_name == "cross-encoder/ms-marco-MiniLM-L-6-v2"
