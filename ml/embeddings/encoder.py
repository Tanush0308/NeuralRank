import torch
from sentence_transformers import SentenceTransformer
from backend.core.config import settings

class Encoder:
    _instance = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return
        self.device = settings.embedding_device if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(settings.embedding_model, device=self.device)
        self.dimension = settings.embedding_dimension
        self._initialized = True

    def encode(self, texts, batch_size=32, show_progress_bar=False):
        """Encodes a list of texts into dense vectors."""
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(
            texts, 
            batch_size=batch_size, 
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True
        )
        return embeddings
