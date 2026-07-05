import numpy as np
import re
import math


# ============================================================
# LTR Feature Schema
# IMPORTANT:
# Do not change ordering.
# Training and inference depend on this exact order.
# ============================================================

FEATURE_NAMES = [

    "bm25_score",

    "bm25_rank",

    "embedding_similarity",

    "vector_rank",

    "rrf_score",

    "hybrid_rank",

    "cross_encoder_score",

    "cross_encoder_rank",

    "query_coverage",

    "exact_match",

    "document_length",

    "normalized_length",

    "freshness_score",

    "click_count",

    "ctr",

    "dwell_time"

]


class LTRFeatureExtractor:

    """
    Converts query-document pairs into LambdaMART features.
    """

    def __init__(self):

        self.feature_names = FEATURE_NAMES


        self.defaults = {

            "scores": 0.0,

            "rank": 9999,

            "freshness": 0.5

        }



    # ========================================================
    # Batch Feature Extraction
    # ========================================================

    def extract_batch(
        self,
        query: str,
        docs: list
    ) -> np.ndarray:


        query = query or ""


        query_lower = query.lower()


        query_tokens = set(

            re.findall(
                r"\w+",
                query_lower
            )

        )


        num_query_tokens = len(
            query_tokens
        )


        batch_features = []



        for doc_data in docs:


            # ----------------------------
            # Text extraction
            # ----------------------------

            doc_text = (

                doc_data.get("text")

                or

                doc_data.get("title")

                or

                ""

            )


            doc_text_lower = doc_text.lower()



            doc_tokens = set(

                re.findall(
                    r"\w+",
                    doc_text_lower
                )

            )



            raw_document_length = len(

                re.findall(
                    r"\w+",
                    doc_text
                )

            )



            # ----------------------------
            # Query coverage
            # ----------------------------


            if num_query_tokens > 0:


                query_coverage = (

                    len(
                        query_tokens.intersection(
                            doc_tokens
                        )
                    )

                    /

                    num_query_tokens

                )


            else:


                query_coverage = 0.0




            # ----------------------------
            # Exact phrase match
            # ----------------------------


            exact_match = (

                1.0

                if query_lower in doc_text_lower

                else

                0.0

            )



            # =================================================
            # IMPORTANT:
            #
            # Use log length for LambdaMART.
            #
            # Prevents:
            # document_length dominating ranking.
            # =================================================


            document_length = math.log1p(

                raw_document_length

            )



            normalized_length = min(

                raw_document_length / 1000.0,

                1.0

            )




            # ----------------------------
            # Feature construction
            # ----------------------------


            features = []



            for name in self.feature_names:



                if name == "bm25_score":


                    value = doc_data.get(

                        "bm25_score",

                        self.defaults["scores"]

                    )



                elif name == "bm25_rank":


                    value = doc_data.get(

                        "bm25_rank",

                        self.defaults["rank"]

                    )




                elif name == "embedding_similarity":


                    value = doc_data.get(

                        "vector_score",

                        self.defaults["scores"]

                    )




                elif name == "vector_rank":


                    value = doc_data.get(

                        "vector_rank",

                        self.defaults["rank"]

                    )




                elif name == "rrf_score":


                    value = doc_data.get(

                        "rrf_score",

                        self.defaults["scores"]

                    )




                elif name == "hybrid_rank":


                    value = doc_data.get(

                        "hybrid_rank",

                        self.defaults["rank"]

                    )




                elif name == "cross_encoder_score":


                    value = doc_data.get(

                        "neural_score",

                        self.defaults["scores"]

                    )




                elif name == "cross_encoder_rank":


                    value = doc_data.get(

                        "neural_rank",

                        self.defaults["rank"]

                    )




                elif name == "query_coverage":


                    value = query_coverage




                elif name == "exact_match":


                    value = exact_match




                elif name == "document_length":


                    value = document_length




                elif name == "normalized_length":


                    value = normalized_length




                elif name == "freshness_score":


                    value = doc_data.get(

                        "freshness_score",

                        self.defaults["freshness"]

                    )




                elif name == "click_count":


                    value = doc_data.get(

                        "click_count",

                        self.defaults["scores"]

                    )




                elif name == "ctr":


                    value = doc_data.get(

                        "ctr",

                        self.defaults["scores"]

                    )




                elif name == "dwell_time":


                    value = doc_data.get(

                        "dwell_time",

                        self.defaults["scores"]

                    )




                else:


                    value = 0.0




                features.append(

                    float(value)

                )



            batch_features.append(

                features

            )



        return np.array(

            batch_features,

            dtype=np.float32

        )




    # ========================================================
    # Single document extraction
    # ========================================================


    def extract(
        self,
        query: str,
        doc_data: dict
    ) -> np.ndarray:


        return self.extract_batch(

            query,

            [doc_data]

        )[0]