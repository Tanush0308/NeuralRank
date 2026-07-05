import json
import time
import numpy as np
from pathlib import Path
import yaml
from collections import defaultdict
import argparse
import sys

from backend.core.config import PROJECT_ROOT
from backend.retrieval.bm25 import BM25Retriever
from ml.ranking.neural_ranker import NeuralRanker
from ml.ranking.reranker import SearchReranker
from backend.services.ranking_pipeline import RankingPipeline

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "experiments" / "reports"

def load_queries():
    queries = []
    with open(PROCESSED_DIR / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            queries.append(record["query_text"])
    return queries

def benchmark_pipeline(name: str, pipeline: RankingPipeline, queries: list, mode: str, retrieval_k: int, top_k: int):
    print(f"\nBenchmarking {name}...")
    
    # Warm-up (skip first 5)
    print("Warming up (5 queries)...")
    for q in queries[:5]:
        pipeline.search(query=q, ranking_mode=mode, retrieval_k=retrieval_k, final_k=top_k)
        
    latencies = []
    
    # Benchmark 100 queries
    print("Benchmarking 100 queries...")
    benchmark_queries = queries[5:105]
    
    for q in benchmark_queries:
        start_time = time.time()
        pipeline.search(query=q, ranking_mode=mode, retrieval_k=retrieval_k, final_k=top_k)
        end_time = time.time()
        
        latency_ms = (end_time - start_time) * 1000
        latencies.append(latency_ms)
        
    avg_latency = np.mean(latencies)
    median_latency = np.median(latencies)
    p50_latency = np.percentile(latencies, 50)
    p95_latency = np.percentile(latencies, 95)
    p99_latency = np.percentile(latencies, 99)
    qps = 1000 / avg_latency if avg_latency > 0 else 0
    
    metrics = {
        "AVG_ms": round(float(avg_latency), 2),
        "Median_ms": round(float(median_latency), 2),
        "P50_ms": round(float(p50_latency), 2),
        "P95_ms": round(float(p95_latency), 2),
        "P99_ms": round(float(p99_latency), 2),
        "QPS": round(float(qps), 2)
    }
    
    return metrics

def print_metrics(name, metrics):
    print(f"{name}:")
    print(f"  AVG: {metrics['AVG_ms']:.0f}ms")
    print(f"  P95: {metrics['P95_ms']:.0f}ms")

def run_latency_benchmark():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    queries = load_queries()
    
    if len(queries) < 105:
        print(f"Warning: Not enough queries for benchmarking. Found {len(queries)}, need at least 105.")
        if len(queries) < 6:
            sys.exit(1)
        
    with open("backend/config/ranking_config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    retrieval_k = config["retrieval"]["candidate_count"]
    final_k = config["retrieval"]["final_results"]
    
    print("Initializing components...")
    bm25_retriever = BM25Retriever()
    
    # Base MiniLM Ranker
    base_ranker = NeuralRanker(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        device=config["neural_ranker"]["device"],
        batch_size=config["neural_ranker"]["batch_size"],
        max_length=config["neural_ranker"]["max_length"],
        model_source="huggingface"
    )
    base_reranker = SearchReranker(base_ranker)
    
    # NeuralRank Ranker
    custom_ranker = NeuralRanker(
        model_name=config["neural_ranker"].get("model_path", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        device=config["neural_ranker"]["device"],
        batch_size=config["neural_ranker"]["batch_size"],
        max_length=config["neural_ranker"]["max_length"],
        model_source=config["neural_ranker"].get("model_source", "local")
    )
    custom_reranker = SearchReranker(custom_ranker)
    
    bm25_pipeline = RankingPipeline(retriever=bm25_retriever, reranker=None)
    minilm_pipeline = RankingPipeline(retriever=bm25_retriever, reranker=base_reranker)
    neuralrank_pipeline = RankingPipeline(retriever=bm25_retriever, reranker=custom_reranker)
    
    bm25_metrics = benchmark_pipeline("BM25 Pipeline", bm25_pipeline, queries, "bm25", retrieval_k, final_k)
    minilm_metrics = benchmark_pipeline("MiniLM Pipeline", minilm_pipeline, queries, "hybrid", retrieval_k, final_k)
    neuralrank_metrics = benchmark_pipeline("NeuralRank Pipeline", neuralrank_pipeline, queries, "hybrid", retrieval_k, final_k)
    
    print("\n==============================")
    print("LATENCY BENCHMARK")
    print("==============================")
    print_metrics("BM25", bm25_metrics)
    print_metrics("MiniLM", minilm_metrics)
    print_metrics("NeuralRank", neuralrank_metrics)
    
    report = {
        "BM25": bm25_metrics,
        "MiniLM": minilm_metrics,
        "NeuralRank": neuralrank_metrics
    }
    
    report_path = REPORTS_DIR / "latency_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
        
    print(f"\nLatency report saved to {report_path}")

if __name__ == "__main__":
    run_latency_benchmark()
