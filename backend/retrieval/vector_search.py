import os

from qdrant_client import QdrantClient

from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct
)

from backend.retrieval.base import BaseRetriever
from backend.core.config import settings
from backend.core.logger import logger


QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = "documents"


class VectorRetriever(BaseRetriever):
    """
    Vector retriever using Qdrant.
    The encoder is injected from ModelManager to ensure a single global instance
    of SentenceTransformer. Call set_encoder() during warmup before first search.
    """
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return
        self.client = QdrantClient(url=QDRANT_URL)
        self.dimension = settings.embedding_dimension
        self._encoder = None
        self._initialized = True

    def set_encoder(self, encoder):
        """
        Called by ModelManager.warmup_models() to inject the shared Encoder singleton.
        This avoids any SentenceTransformer instantiation during search requests.
        """
        self._encoder = encoder

    def _get_encoder(self):
        """
        Lazy fallback: if set_encoder() was never called (e.g. standalone use),
        import from ModelManager. This ensures we never construct a second
        SentenceTransformer instance.
        """
        if self._encoder is None:
            from backend.search_engine.model_manager import ModelManager
            self._encoder = ModelManager().get_embedding_model()
        return self._encoder

    def create_collection(self):
        collections = (
            self.client
            .get_collections()
            .collections
        )
        exists = any(
            collection.name == COLLECTION_NAME
            for collection in collections
        )
        if exists:
            logger.info(f"Collection {COLLECTION_NAME} already exists.")
            return

        logger.info(f"Creating Qdrant collection {COLLECTION_NAME}...")
        self.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=self.dimension,
                distance=Distance.COSINE
            )
        )

    def index_documents(self, doc_ids, texts, embeddings):
        points = []
        for i, (doc_id, text) in enumerate(zip(doc_ids, texts)):
            points.append(
                PointStruct(
                    id=i,
                    vector=embeddings[i].tolist(),
                    payload={"doc_id": str(doc_id), "text": text}
                )
            )

        batch_size = 500
        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=COLLECTION_NAME,
                points=points[i:i + batch_size]
            )
        logger.info("Qdrant indexing completed.")

    def encode_query(self, query: str):
        encoder = self._get_encoder()
        embedding = encoder.encode([query])
        return embedding[0]

    def search(self, query: str, top_k: int = 100) -> list:
        try:
            query_vector = self.encode_query(query)
            response = self.client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_vector.tolist(),
                limit=top_k,
                with_payload=True
            )
        except Exception as e:
            logger.error(f"Qdrant search failed: {e}")
            return []

        results = []
        for rank, point in enumerate(response.points, start=1):
            results.append({
                "doc_id": point.payload["doc_id"],
                "text": point.payload.get("text", ""),
                "vector_score": point.score,
                "vector_rank": rank
            })
        return results