import time
import asyncio
import numpy as np
import pandas as pd
from typing import Dict, Any

from backend.analytics.feedback_service import FeedbackService

from backend.search_engine.model_manager import ModelManager
from backend.search_engine.cache_manager import SearchCache
from backend.search_engine.async_retriever import AsyncHybridRetriever
from backend.search_engine.tracer import SearchTracer
from backend.search_engine.batch_processor import BatchProcessor
from ml.query.pipeline import QueryIntelligencePipeline
from ml.ranking.reranker import SearchReranker
from ml.ltr.features import LTRFeatureExtractor
from backend.core.logger import logger


class SearchOrchestrator:
    def __init__(self, enable_ltr=True, enable_query_intelligence=True):
        self.enable_ltr = enable_ltr
        self.enable_query_intelligence = enable_query_intelligence

        # Core Managers — all singletons, constructed once at startup
        self.model_manager = ModelManager()
        self.cache = SearchCache()

        # Feedback Service
        self.feedback_service = FeedbackService()

        # Pipelines — singletons (no reconstruction per request)
        self.qi_pipeline = QueryIntelligencePipeline()
        self.hybrid_search = AsyncHybridRetriever()

        # Feature extractor is stateless — safe to reuse
        self.feature_extractor = LTRFeatureExtractor()

        # Config hash for cache key
        self.config_hash = f"qi={enable_query_intelligence}_ltr={enable_ltr}"

        # Neural ranker loaded from ModelManager singleton
        self.neural_ranker = self.model_manager.get_neural_ranker()
        self.search_reranker = SearchReranker(self.neural_ranker)

    async def async_search(self, query: str) -> Dict[str, Any]:
        tracer = SearchTracer()

        # 0. Check Cache
        cached_result = self.cache.get(query, self.config_hash)
        if cached_result:
            return {
                "results": cached_result["results"],
                "query_analysis": cached_result.get("query_analysis", {}),
                "pipeline": cached_result.get("pipeline", "CACHE"),
                "cache_hit": True,
                "latency_ms": tracer.finish()["total_ms"],
                "trace": tracer.finish()
            }

        # Setup variables
        optimized_query = query
        query_analysis = {}
        results = []
        pipeline_used = "BM25"

        try:
            # 1. Query Intelligence
            tracer.start("query_processing")
            if self.enable_query_intelligence:
                qi_result = self.qi_pipeline.analyze(query)
                optimized_query = qi_result.get("optimized_query", query)
                query_analysis = qi_result
            tracer.end("query_processing")

            # 2. Async Hybrid Retrieval (BM25 + Vector truly in parallel)
            tracer.start("retrieval")
            results = await self.hybrid_search.async_search(optimized_query, top_k=100)
            tracer.end("retrieval")
            pipeline_used = "Hybrid"

            if not results:
                response = self._format_response(results, query_analysis, pipeline_used, False, tracer)
                return response

            # 3. Neural Ranking — full 100 candidates
            # Run in thread so the event loop is not blocked during GPU inference.
            # With PyTorch CUDA (RTX 4060) this completes in ~50–100ms for 100 docs.
            tracer.start("neural")
            neural_results = await asyncio.to_thread(
                self.search_reranker.rerank, optimized_query, results, 100
            )
            for idx, res in enumerate(neural_results):
                res["neural_rank"] = idx + 1
            results = neural_results
            pipeline_used = "NeuralRank"
            tracer.end("neural")

            # 4. LambdaMART LTR — run in thread to avoid blocking event loop
            if self.enable_ltr:
                tracer.start("ltr")
                ltr_model, ltr_processor = self.model_manager.get_ltr_model()

                if ltr_model and ltr_processor:
                    def _run_ltr(results_ref):
                        X = self.feature_extractor.extract_batch(optimized_query, results_ref)
                        if len(X) > 0:
                            for i, doc in enumerate(results_ref):
                                doc["features"] = X[i].tolist()
                            X_arr = np.array(X, dtype=np.float32)
                            X_arr = ltr_processor.transform(X_arr)
                            X_df = pd.DataFrame(X_arr, columns=self.feature_extractor.feature_names)
                            ltr_scores = ltr_model.predict(X_df)
                            for i, doc in enumerate(results_ref):
                                doc["ltr_score"] = float(ltr_scores[i])
                            return sorted(results_ref, key=lambda x: x["ltr_score"], reverse=True)
                        return results_ref

                    results = await asyncio.to_thread(_run_ltr, results)
                    pipeline_used = "LTR"
                tracer.end("ltr")

        except Exception as e:
            logger.error(f"Pipeline error at {pipeline_used} level: {e}")

        # 5. Trim to top-10 and cache
        results = results[:10]

        cache_data = {
            "results": results,
            "query_analysis": query_analysis,
            "pipeline": pipeline_used
        }
        # Fire-and-forget cache set in background thread to avoid blocking event loop
        loop = asyncio.get_running_loop()
        loop.run_in_executor(None, self.cache.set, query, self.config_hash, cache_data)

        # ---------------------------------------------------------------
        # CRITICAL: Freeze the latency timer HERE, before any analytics I/O.
        # The reported latency covers: QI → Retrieval → NeuralRank → LTR only.
        # ---------------------------------------------------------------
        response = self._format_response(results, query_analysis, pipeline_used, False, tracer)

        # Fire-and-forget feedback logging — happens AFTER latency is frozen
        try:
            self.feedback_service.log_search({
                "original_query": query,
                "normalized_query": query_analysis.get("normalized_query", query),
                "intent": query_analysis.get("intent", ""),
                "difficulty": query_analysis.get("difficulty", ""),
                "ranking_mode": "hybrid",
                "pipeline_version": "3.4.1",
                "cache_hit": False,
                "latency_ms": response["latency_ms"],
                "total_latency": response["latency_ms"],
                "retrieval_latency": response["trace"].get("retrieval", 0),
                "reranking_latency": response["trace"].get("neural", 0),
                "ltr_latency": response["trace"].get("ltr", 0),
                "query_processing_latency": response["trace"].get("query_processing", 0),
                "result_count": len(results),
                "results": results
            })
        except Exception as log_err:
            logger.warning(f"Failed to queue search log: {log_err}")

        return response

    def _format_response(self, results, analysis, pipeline, cache_hit, tracer):
        # tracer.finish() freezes total_ms on first call — safe to call multiple times
        trace = tracer.finish()
        latency_ms = trace["total_ms"]

        return {
            "results": results,
            "query_analysis": analysis,
            "pipeline": pipeline,
            "cache_hit": cache_hit,
            "latency_ms": latency_ms,
            "trace": trace
        }

    def search(self, query: str) -> Dict[str, Any]:
        """Synchronous wrapper for async_search"""
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import nest_asyncio
            nest_asyncio.apply()
        return asyncio.run(self.async_search(query))
