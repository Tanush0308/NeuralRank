import pytest
from ml.training.trainer import NeuralRankTrainer
from sentence_transformers import InputExample

@pytest.fixture
def dummy_config():
    return {
        "model": {"base_model": "cross-encoder/ms-marco-MiniLM-L-6-v2"},
        "training": {
            "epochs": 1,
            "batch_size": 2,
            "learning_rate": 2e-5,
            "fp16": False,
            "evaluation_steps": 10
        },
        "checkpoint": {"save_dir": "tests/dummy_checkpoint"}
    }
    
def test_trainer_initialization(dummy_config):
    trainer = NeuralRankTrainer(dummy_config)
    assert trainer.model is not None
