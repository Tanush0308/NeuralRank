import os
from elasticsearch import Elasticsearch, helpers
from backend.retrieval.base import BaseRetriever
from backend.core.logger import logger

ES_URL = os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
INDEX_NAME = "msmarco_passages"


class BM25Retriever(BaseRetriever):
    """
    BM25 retriever using Elasticsearch.
    Singleton: only one Elasticsearch client is created for the process lifetime.
    Connection pooling is tuned for low-latency single-host deployments.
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

        self.es = Elasticsearch(
            ES_URL,
            # Reuse HTTP connections — avoids TCP handshake per request
            http_compress=True,
            max_retries=3,
            retry_on_timeout=True,
            # Keep connections alive between requests
            connections_per_node=10,
        )
        self._initialized = True

    def create_index(self):
        logger.info(f"Creating index {INDEX_NAME}...")
        if self.es.indices.exists(index=INDEX_NAME):
            self.es.indices.delete(index=INDEX_NAME)

        settings = {
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "analysis": {
                    "analyzer": {
                        "default": {
                            "type": "english"
                        }
                    }
                }
            },
            "mappings": {
                "properties": {
                    "doc_id": {"type": "keyword"},
                    "title": {"type": "text"},
                    "text": {"type": "text"}
                }
            }
        }
        self.es.indices.create(index=INDEX_NAME, body=settings)
        logger.info(f"Index {INDEX_NAME} created.")

    def index_documents(self, documents: list):
        """
        documents is a list of dicts: {"doc_id": "", "title": "", "text": ""}
        """
        actions = [
            {
                "_index": INDEX_NAME,
                "_id": doc["doc_id"],
                "_source": doc
            }
            for doc in documents
        ]
        helpers.bulk(self.es, actions)
        self.es.indices.refresh(index=INDEX_NAME)

    def search(self, query: str, top_k: int = 100) -> list:
        body = {
            "query": {
                "multi_match": {
                    "query": query,
                    "fields": ["title", "text"]
                }
            },
            "size": top_k
        }

        try:
            res = self.es.search(index=INDEX_NAME, body=body)
        except Exception as e:
            logger.error(f"Elasticsearch search failed: {e}")
            return []

        results = []
        for rank, hit in enumerate(res["hits"]["hits"], start=1):
            results.append({
                "doc_id": hit["_source"]["doc_id"],
                "text": hit["_source"].get("text", ""),
                "bm25_score": hit["_score"],
                "bm25_rank": rank
            })

        return results
