import torch
from sentence_transformers import SentenceTransformer
from backend.core.config import settings

class Encoder:
    def __init__(self):
        self.device = settings.embedding_device if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(settings.embedding_model, device=self.device)
        self.dimension = settings.embedding_dimension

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
