import time

from backend.retrieval.bm25 import BM25Retriever

from backend.retrieval.vector_search import VectorRetriever

from backend.core.config import settings

from backend.core.logger import logger



class HybridSearchEngine:


    def __init__(self):


        self.bm25_retriever = BM25Retriever()


        self.vector_retriever = VectorRetriever()


        self.rrf_k = settings.rrf_k





    def reciprocal_rank_fusion(
        self,
        bm25_results,
        vector_results
    ):


        doc_map = {}



        # BM25 rankings

        for rank, result in enumerate(
            bm25_results
        ):


            doc_id = str(
                result["doc_id"]
            )


            if doc_id not in doc_map:


                doc_map[doc_id] = {


                    "doc_id": doc_id,


                    "text": result.get(
                        "text",
                        ""
                    ),


                    "bm25_score": result.get(
                        "bm25_score",
                        0.0
                    ),

                    "bm25_rank": result.get(
                        "bm25_rank",
                        9999
                    ),

                    "vector_score": 0.0,
                    "vector_rank": 9999,

                    "rrf_score": 0.0

                }



            doc_map[doc_id]["rrf_score"] += (

                1.0
                /
                (
                    self.rrf_k
                    +
                    rank
                    +
                    1
                )

            )




        # Vector rankings

        for rank, result in enumerate(
            vector_results
        ):


            doc_id = str(
                result["doc_id"]
            )



            if doc_id not in doc_map:


                doc_map[doc_id] = {


                    "doc_id": doc_id,


                    "text": result.get(
                        "text",
                        ""
                    ),


                    "bm25_score": 0.0,
                    "bm25_rank": 9999,

                    "vector_score": result.get(
                        "vector_score",
                        0.0
                    ),
                    
                    "vector_rank": result.get(
                        "vector_rank",
                        9999
                    ),

                    "rrf_score": 0.0

                }



            else:


                doc_map[doc_id]["vector_score"] = (
                    result.get(
                        "vector_score",
                        0.0
                    )
                )
                
                doc_map[doc_id]["vector_rank"] = (
                    result.get(
                        "vector_rank",
                        9999
                    )
                )



            doc_map[doc_id]["rrf_score"] += (

                1.0
                /
                (
                    self.rrf_k
                    +
                    rank
                    +
                    1
                )

            )




        ranked_results = sorted(

            doc_map.values(),

            key=lambda x: x["rrf_score"],

            reverse=True

        )



        for index, doc in enumerate(
            ranked_results
        ):


            doc["hybrid_rank"] = index + 1



        return ranked_results





    def search(
        self,
        query: str,
        top_k: int = 10
    ):


        try:


            start_time = time.time()



            bm25_results = self.bm25_retriever.search(


                query,


                top_k=settings.bm25_top_k


            )



            vector_results = self.vector_retriever.search(


                query,


                top_k=settings.vector_top_k


            )



            results = self.reciprocal_rank_fusion(

                bm25_results,

                vector_results

            )



            results = results[
                :top_k
            ]



            latency_ms = (

                time.time()

                -

                start_time

            ) * 1000




            return results



        except Exception as e:


            logger.error(

                f"Hybrid search failed: {e}"

            )


            return []