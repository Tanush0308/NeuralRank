import argparse
import time
import asyncio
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
        "--query-intelligence",
        action="store_true",
        help="Enable Phase 3.2 Query Intelligence preprocessing"
    )
    
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Show LTR score explanation"
    )

    parser.add_argument(
        "--production",
        action="store_true",
        help="Use Phase 3.3 Production SearchOrchestrator"
    )

    parser.add_argument(
        "--log-feedback",
        action="store_true",
        help="Simulate user interactions for Phase 3.4.1 feedback logging"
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
    # PRODUCTION MODE (Phase 3.3)
    # ===============================

    if args.production:
        print("\n================================")
        print("PRODUCTION MODE (Phase 3.3)")
        print("================================")
        
        async def run_production():
            from backend.search_engine.orchestrator import SearchOrchestrator
            from backend.search_engine.model_manager import ModelManager
            from backend.database.session import async_engine
            import uuid
            
            # Warmup
            manager = ModelManager()
            manager.warmup_models()
            
            orchestrator = SearchOrchestrator(
                enable_ltr=args.ltr if args.ltr else True,
                enable_query_intelligence=args.query_intelligence if args.query_intelligence else True
            )
            
            # Use orchestrator's feedback service
            fs = orchestrator.feedback_service
            fs.start()
            
            start_time = time.time()
            result_payload = await orchestrator.async_search(args.query)
            search_latency = (time.time() - start_time) * 1000
            
            # Print latency immediately
            print(f"\nTotal Search Time: {search_latency:.2f} ms\n")
            
            results = result_payload["results"]
            
            if args.explain and result_payload.get("query_analysis"):
                print("\nQuery Intelligence Analysis:")
                print(result_payload["query_analysis"])
                print("\nTrace:")
                print(result_payload["trace"])
                
            if args.log_feedback:
                session_id = str(uuid.uuid4())
                print("\n================================")
                print("SIMULATING FEEDBACK LOGGING")
                print("================================")
                
                # Start session
                fs.log_session_start({"session_id": session_id})
                await asyncio.sleep(0.1)
                
                if len(results) > 0:
                    top_result = results[0]
                    doc_id = top_result.get("document_id") or top_result.get("id", "doc_1")
                    click_id = str(uuid.uuid4())
                    
                    # Click
                    print("Simulating click on rank 1...")
                    fs.log_click({
                        "search_id": "cli_search_simulated_" + session_id, 
                        "document_id": doc_id,
                        "clicked_rank": 1,
                        "session_id": session_id,
                        "time_after_search_ms": 1200.0,
                        "click_id": click_id
                    })
                    
                    # Dwell
                    print("Simulating 45 second dwell time (Good Engagement)...")
                    fs.log_dwell({
                        "click_id": click_id,
                        "dwell_seconds": 45.0
                    })
                
                # Close session
                print("Simulating session end...")
                fs.log_session_end(session_id)
                
                print("Waiting for batch writer to flush queue to PostgreSQL...")
                await asyncio.sleep(3.0)
                print("Feedback simulation complete.")
                
            await fs.stop()
            await async_engine.dispose()
            
            # Cancel remaining tasks
            pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
                
            # For Windows ProactorEventLoop cleanup
            await asyncio.sleep(0.1)
            
            return result_payload
            
        result_payload = asyncio.run(run_production())
        results = result_payload["results"]

    # ===============================
    # LTR MODE (Legacy)
    # ===============================

    elif args.ltr:

        print("LTR Engine: Enabled")
        
        search_query = args.query

        if args.query_intelligence:
            from ml.query.pipeline import QueryIntelligencePipeline
            qi_pipeline = QueryIntelligencePipeline()
            qi_result = qi_pipeline.analyze(args.query)
            
            print("\n================================")
            print("Query Intelligence")
            print("================================")
            print(f"Original: {qi_result['original_query']}")
            print(f"Optimized: {qi_result['optimized_query']}")
            print(f"Intent: {qi_result['intent']}")
            print(f"Difficulty: {qi_result['difficulty']}")
            print(f"Confidence: {qi_result['query_confidence']}")
            
            entities_str = ", ".join([e["text"] for e in qi_result["entities"]])
            if entities_str:
                print(f"Entities: {entities_str}")
            print("================================\n")
            
            if args.explain and "timing" in qi_result:
                print("Query Intelligence Timing:")
                for k, v in qi_result["timing"].items():
                    print(f"{k}: {v} ms")
                print("")
            
            search_query = qi_result['optimized_query']

        start_time = time.time()

        pipeline = LTRSearchRanker()

        results = pipeline.search(
            query=search_query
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
    if not args.production:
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
            
        try:
            print(f"Title: {title}")
        except UnicodeEncodeError:
            print(f"Title: {title.encode('ascii', 'ignore').decode('ascii')}")
        print(f"BM25: {result.get('bm25_score', 0):.4f}")
        
        if "vector_score" in result:
            print(f"Vector: {result['vector_score']:.4f}")
            
        if "neural_score" in result:
            print(f"NeuralRank: {result['neural_score']:.4f}")
            
        if "ltr_score" in result:
            print(f"LTR: {result['ltr_score']:.4f}")

    if not args.production and args.ltr and args.explain and len(results) > 0:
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