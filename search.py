import argparse
import time
import yaml

from backend.retrieval.bm25 import BM25Retriever
from backend.services.ranking_pipeline import RankingPipeline

from ml.ranking.neural_ranker import NeuralRanker
from ml.ranking.reranker import SearchReranker
from ml.ltr.inference import LTRSearchRanker


def load_config():
    """
    Load ranking configuration.
    """
    with open("backend/config/ranking_config.yaml", "r") as f:
        return yaml.safe_load(f)


def main():

    parser = argparse.ArgumentParser(
        description="NeuralRank CLI Search"
    )

    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="Search query"
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["bm25", "hybrid"],
        default=None,
        help="Ranking mode"
    )

    parser.add_argument(
        "--ltr",
        action="store_true",
        help="Use Learning-To-Rank engine"
    )
    
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Show LTR score explanation"
    )

    args = parser.parse_args()


    # ===============================
    # Load configuration
    # ===============================

    config = load_config()

    ranking_mode = (
        args.mode
        if args.mode
        else config["ranking"]["mode"]
    )

    retrieval_k = config["retrieval"]["candidate_count"]
    final_k = config["retrieval"]["final_results"]


    print("\n==============================")
    print("NeuralRank Search Engine")
    print("==============================")

    print(f"\nQuery: {args.query}")
    print(f"Ranking Mode: {ranking_mode.upper()}")


    # ===============================
    # LTR MODE
    # ===============================

    if args.ltr:

        print("LTR Engine: Enabled")

        start_time = time.time()

        pipeline = LTRSearchRanker()

        results = pipeline.search(
            query=args.query
        )


    # ===============================
    # NORMAL BM25 / HYBRID MODE
    # ===============================

    else:

        print("LTR Engine: Disabled")

        bm25_retriever = BM25Retriever()

        neural_reranker = None


        if (
            config["neural_ranker"]["enabled"]
            and ranking_mode == "hybrid"
        ):

            print("Neural Ranking: Enabled")

            ranker_cfg = config["neural_ranker"]

            if ranker_cfg.get("model_source") == "local":

                model_name = ranker_cfg.get(
                    "model_path"
                )

            else:

                model_name = ranker_cfg.get(
                    "model_name",
                    "cross-encoder/ms-marco-MiniLM-L-6-v2"
                )


            neural_ranker = NeuralRanker(
                model_name=model_name,
                device=ranker_cfg["device"],
                batch_size=ranker_cfg["batch_size"],
                max_length=ranker_cfg["max_length"],
                model_source=ranker_cfg.get(
                    "model_source",
                    "huggingface"
                )
            )


            print(
                f"Device: {neural_ranker.device.upper()}"
            )


            neural_reranker = SearchReranker(
                neural_ranker
            )

        else:

            print("Neural Ranking: Disabled")


        print(
            f"BM25 Candidates: {retrieval_k}\n"
        )


        pipeline = RankingPipeline(
            retriever=bm25_retriever,
            reranker=neural_reranker
        )


        start_time = time.time()


        results = pipeline.search(
            query=args.query,
            ranking_mode=ranking_mode,
            retrieval_k=retrieval_k,
            final_k=final_k
        )


    # ===============================
    # Timing
    # ===============================

    total_time = (
        time.time() - start_time
    ) * 1000


    print(
        f"\nTotal Search Time: {total_time:.2f} ms\n"
    )


    # -------------------------------
    # Display Results
    # -------------------------------

    print("==============================")
    print("Results")
    print("==============================")

    for index, result in enumerate(results[:10], start=1):
        print(f"\n{index}.")
        
        title = result.get("title")
        if not title:
            title = result.get("text", "N/A")[:80] + "..."
            
        print(f"Title: {title}")
        print(f"BM25: {result.get('bm25_score', 0):.4f}")
        
        if "vector_score" in result:
            print(f"Vector: {result['vector_score']:.4f}")
            
        if "neural_score" in result:
            print(f"NeuralRank: {result['neural_score']:.4f}")
            
        if "ltr_score" in result:
            print(f"LTR: {result['ltr_score']:.4f}")

    if args.ltr and args.explain and len(results) > 0:
        print("\n==============================")
        print("LTR Explanation:")
        best_doc = results[0]
        if "features" in best_doc:
            import numpy as np
            features = np.array(best_doc["features"], dtype=np.float32)
            features = pipeline.processor.transform(features)
            exp = pipeline.lambdamart.explain(features, pipeline.feature_extractor.feature_names)
            print(f"Final Score: {exp['final_score']:.2f}")
            print("\nTop Signals:")
            for signal in exp["important_features"]:
                print(signal)
        print("==============================")

if __name__ == "__main__":
    main()