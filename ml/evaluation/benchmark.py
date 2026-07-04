import json
import time

from backend.core.config import PROJECT_ROOT

from backend.retrieval.bm25 import BM25Retriever
from backend.retrieval.vector_search import VectorRetriever
from backend.retrieval.hybrid_search import HybridSearchEngine

from ml.evaluation.metrics import (
    mrr_at_k,
    ndcg_at_k,
    recall_at_k
)


DATA_DIR = PROJECT_ROOT / "data"

PROCESSED_DIR = DATA_DIR / "processed"

EXPERIMENTS_DIR = PROJECT_ROOT / "ml" / "experiments"



def load_qrels():

    qrels = {}


    with open(
        PROCESSED_DIR / "qrels.jsonl",
        "r",
        encoding="utf-8"
    ) as f:


        for line in f:


            record = json.loads(line)


            query_id = str(
                record["query_id"]
            )


            doc_id = str(
                record["doc_id"]
            )


            if query_id not in qrels:

                qrels[query_id] = set()


            if record["relevance_score"] > 0:

                qrels[query_id].add(
                    doc_id
                )


    return qrels




def load_queries():

    queries = []


    with open(
        PROCESSED_DIR / "queries.jsonl",
        "r",
        encoding="utf-8"
    ) as f:


        for line in f:


            record = json.loads(line)


            queries.append(

                (
                    str(record["query_id"]),

                    record["query_text"]
                )

            )


    return queries




def evaluate_retriever(
    name,
    retriever,
    queries,
    qrels,
    top_k=10
):


    print(
        f"\nEvaluating {name}..."
    )


    all_results = []

    latencies = []


    for query_id, query_text in queries:


        start = time.time()


        results = retriever.search(
            query_text,
            top_k=top_k
        )


        latency = (
            time.time()
            -
            start
        ) * 1000


        latencies.append(
            latency
        )


        retrieved_docs = [


            str(doc["doc_id"])


            for doc in results

        ]


        all_results.append(

            (
                query_id,
                retrieved_docs
            )

        )


    return {


        "MRR@10": mrr_at_k(
            all_results,
            qrels,
            k=10
        ),


        "NDCG@10": ndcg_at_k(
            all_results,
            qrels,
            k=10
        ),


        "Recall@10": recall_at_k(
            all_results,
            qrels,
            k=10
        ),


        "Avg_Latency_ms": sum(latencies)
        /
        len(latencies)

    }




def run_benchmark():


    print(
        "Loading evaluation data..."
    )


    qrels = load_qrels()

    queries = load_queries()


    sample_size = min(
        100,
        len(queries)
    )


    sample_queries = queries[
        :sample_size
    ]


    print(
        f"Benchmarking {sample_size} queries"
    )



    bm25 = BM25Retriever()


    vector = VectorRetriever()


    hybrid = HybridSearchEngine()



    metrics = {


        "BM25": evaluate_retriever(
            "BM25",
            bm25,
            sample_queries,
            qrels
        ),


        "Vector": evaluate_retriever(
            "Vector",
            vector,
            sample_queries,
            qrels
        ),


        "Hybrid": evaluate_retriever(
            "Hybrid",
            hybrid,
            sample_queries,
            qrels
        )

    }



    print(
        json.dumps(
            metrics,
            indent=2
        )
    )



    EXPERIMENTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    output_file = (
        EXPERIMENTS_DIR
        /
        "phase1_baseline.json"
    )


    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:


        json.dump(
            metrics,
            f,
            indent=2
        )



    print(
        f"\nSaved results to {output_file}"
    )




if __name__ == "__main__":


    run_benchmark()