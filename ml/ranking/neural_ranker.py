import torch
import time
from sentence_transformers import CrossEncoder
from backend.core.logger import logger

class NeuralRanker:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_name: str, device: str = "auto", batch_size: int = 32, max_length: int = 512, model_source: str = "huggingface"):
        if getattr(self, "_initialized", False):
            return
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.model_source = model_source
        
        if self.model_source == "local":
            import os
            if os.path.exists(self.model_name):
                logger.info(f"Loading LOCAL NeuralRank model from {self.model_name}")
            else:
                logger.warning(f"Local model {self.model_name} not found! Falling back to pretrained MiniLM")
                self.model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        logger.info(f"Loading Neural Ranker... Model: {self.model_name}, Device: {self.device}")
        
        self.model = CrossEncoder(self.model_name, device=self.device, max_length=self.max_length)
        
        logger.info("Neural Ranker Loaded. Running warmup...")
        self._warmup()
        self._initialized = True

    def _warmup(self):
        # Warmup to initialize CUDA kernels and avoid first-request latency
        self.score("test query", "test document")
        logger.info("Model warmup completed.")

    def score(self, query: str, document: str) -> float:
        """Score a single query-document pair."""
        return float(self.model.predict([(query, document)])[0])

    def batch_score(self, query: str, documents: list[str]) -> list[float]:
        """Score a batch of query-document pairs."""
        if not documents:
            return []
            
        pairs = [(query, doc) for doc in documents]
        
        # predict returns a numpy array, we convert to list of floats
        scores = self.model.predict(pairs, batch_size=self.batch_size)
        return scores.tolist()
