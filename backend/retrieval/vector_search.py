import os

from qdrant_client import QdrantClient

from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct
)

from backend.retrieval.base import BaseRetriever

from ml.embeddings.encoder import Encoder

from backend.core.config import settings

from backend.core.logger import logger



QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "http://localhost:6333"
)


COLLECTION_NAME = "documents"




class VectorRetriever(BaseRetriever):


    def __init__(self):


        self.client = QdrantClient(
            url=QDRANT_URL
        )


        self.encoder = Encoder()


        self.dimension = settings.embedding_dimension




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


            logger.info(
                f"Collection {COLLECTION_NAME} already exists."
            )


            return



        logger.info(
            f"Creating Qdrant collection {COLLECTION_NAME}..."
        )



        self.client.create_collection(


            collection_name=COLLECTION_NAME,


            vectors_config=VectorParams(

                size=self.dimension,

                distance=Distance.COSINE

            )

        )





    def index_documents(
        self,
        doc_ids,
        texts,
        embeddings
    ):



        points = []



        for i, (doc_id, text) in enumerate(
            zip(doc_ids, texts)
        ):



            points.append(


                PointStruct(

                    id=i,


                    vector=embeddings[i].tolist(),


                    payload={


                        "doc_id": str(doc_id),


                        "text": text


                    }

                )

            )




        batch_size = 500



        for i in range(
            0,
            len(points),
            batch_size
        ):


            self.client.upsert(


                collection_name=COLLECTION_NAME,


                points=points[
                    i:i + batch_size
                ]

            )



        logger.info(
            "Qdrant indexing completed."
        )





    def encode_query(
        self,
        query: str
    ):



        embedding = self.encoder.encode(
            [
                query
            ]
        )


        return embedding[0]





    def search(
        self,
        query: str,
        top_k: int = 100
    ) -> list:



        try:


            query_vector = self.encode_query(
                query
            )



            response = self.client.query_points(


                collection_name=COLLECTION_NAME,


                query=query_vector.tolist(),


                limit=top_k,


                with_payload=True

            )



        except Exception as e:


            logger.error(

                f"Qdrant search failed: {e}"

            )


            return []




        results = []

        for rank, point in enumerate(response.points, start=1):

            results.append(

                {

                    "doc_id": point.payload["doc_id"],

                    "text": point.payload.get(
                        "text",
                        ""
                    ),

                    "vector_score": point.score,
                    "vector_rank": rank

                }

            )

        return results