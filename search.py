import argparse
import time
import yaml

from backend.retrieval.bm25 import BM25Retriever
from backend.services.ranking_pipeline import RankingPipeline

from ml.ranking.neural_ranker import NeuralRanker
from ml.ranking.reranker import SearchReranker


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
        help="Ranking mode: bm25 or hybrid"
    )

    args = parser.parse_args()


    # -------------------------------
    # Load configuration
    # -------------------------------

    config = load_config()


    # CLI mode overrides YAML mode
    if args.mode:
        ranking_mode = args.mode
    else:
        ranking_mode = config["ranking"]["mode"]


    retrieval_k = config["retrieval"]["candidate_count"]
    final_k = config["retrieval"]["final_results"]


    print("\n==============================")
    print("NeuralRank Search Engine")
    print("==============================")

    print(f"\nQuery: {args.query}")
    print(f"Ranking Mode: {ranking_mode.upper()}")


    # -------------------------------
    # Initialize BM25 Retriever
    # -------------------------------

    bm25_retriever = BM25Retriever()


    # -------------------------------
    # Initialize Neural Ranker
    # Only for hybrid mode
    # -------------------------------

    neural_reranker = None


    if config["neural_ranker"]["enabled"] and ranking_mode == "hybrid":
        print("Neural Ranking: Enabled")
        ranker_cfg = config["neural_ranker"]
        
        model_name = ranker_cfg.get("model_path", "cross-encoder/ms-marco-MiniLM-L-6-v2") if ranker_cfg.get("model_source") == "local" else ranker_cfg.get("model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        
        neural_ranker = NeuralRanker(
            model_name=model_name,
            device=ranker_cfg["device"],
            batch_size=ranker_cfg["batch_size"],
            max_length=ranker_cfg["max_length"],
            model_source=ranker_cfg.get("model_source", "huggingface")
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


    # -------------------------------
    # Build Ranking Pipeline
    # -------------------------------

    pipeline = RankingPipeline(

        retriever=bm25_retriever,

        reranker=neural_reranker

    )


    # -------------------------------
    # Execute Search
    # -------------------------------

    start_time = time.time()


    results = pipeline.search(

        query=args.query,

        ranking_mode=ranking_mode,

        retrieval_k=retrieval_k,

        final_k=final_k

    )


    total_time = (
        time.time() - start_time
    ) * 1000



    print(
        f"Total Search Time: {total_time:.2f} ms\n"
    )



    # -------------------------------
    # Display Results
    # -------------------------------


    print("==============================")
    print("Results")
    print("==============================")


    for index, result in enumerate(results, start=1):


        print(f"\n{index}.")


        title = result.get("title")


        if not title:

            title = (
                result.get(
                    "text",
                    "N/A"
                )[:80]
                + "..."
            )


        print(
            f"Title: {title}"
        )


        print(
            f"BM25 Score: {result.get('bm25_score', 0):.4f}"
        )


        if "neural_score" in result:

            print(
                f"Neural Score: {result['neural_score']:.4f}"
            )



if __name__ == "__main__":

    main()