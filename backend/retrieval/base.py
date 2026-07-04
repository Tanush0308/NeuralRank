from abc import ABC, abstractmethod

class BaseRetriever(ABC):
    @abstractmethod
    def search(self, query: str, top_k: int) -> list:
        """
        Abstract method for search.
        Should return a list of dictionaries:
        [
            {
                "doc_id": "...",
                "text": "...",
                "score": float
            }
        ]
        """
        pass
