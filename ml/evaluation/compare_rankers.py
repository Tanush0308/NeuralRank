import json
import time
from pathlib import Path
import yaml

from backend.core.config import PROJECT_ROOT
from ml.evaluation.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from backend.retrieval.bm25 import BM25Retriever
from ml.ranking.neural_ranker import NeuralRanker
from ml.ranking.reranker import SearchReranker
from backend.services.ranking_pipeline import RankingPipeline

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

def load_config():
    with open("backend/config/ranking_config.yaml", "r") as f:
        return yaml.safe_load(f)

def load_qrels():
    qrels = {}
    with open(PROCESSED_DIR / "qrels.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            query_id = str(record["query_id"])
            doc_id = str(record["doc_id"])
            if query_id not in qrels:
                qrels[query_id] = set()
            if record["relevance_score"] > 0:
                qrels[query_id].add(doc_id)
    return qrels

def load_queries():
    queries = []
    with open(PROCESSED_DIR / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            queries.append((str(record["query_id"]), record["query_text"]))
    return queries

def evaluate_pipeline(name: str, pipeline: RankingPipeline, mode: str, queries: list, qrels: dict, retrieval_k: int, top_k: int):
    print(f"Evaluating {name}...")
    
    all_results = []
    latencies = []
    
    for query_id, query_text in queries:
        start = time.time()
        
        results = pipeline.search(
            query=query_text,
            ranking_mode=mode,
            retrieval_k=retrieval_k,
            final_k=top_k
        )
        
        latency = (time.time() - start) * 1000
        latencies.append(latency)
        
        retrieved_docs = [str(doc["doc_id"]) for doc in results]
        all_results.append((query_id, retrieved_docs))
        
    metrics = {
        "NDCG@10": ndcg_at_k(all_results, qrels, k=10),
        "MRR@10": mrr_at_k(all_results, qrels, k=10),
        "Recall@10": recall_at_k(all_results, qrels, k=10),
        "Latency": sum(latencies) / len(latencies)
    }
    
    return metrics

def run_comparison():
    print("Loading evaluation data...")
    qrels = load_qrels()
    queries = load_queries()
    
    sample_size = min(100, len(queries))
    sample_queries = queries[:sample_size]
    
    print(f"Benchmarking {sample_size} queries\n")
    
    config = load_config()
    retrieval_k = config["retrieval"]["candidate_count"]
    final_k = config["retrieval"]["final_results"]
    ranker_cfg = config["neural_ranker"]
    
    # Initialize components
    bm25_retriever = BM25Retriever()
    neural_ranker = NeuralRanker(
        model_name=ranker_cfg["model_name"],
        device=ranker_cfg["device"],
        batch_size=ranker_cfg["batch_size"],
        max_length=ranker_cfg["max_length"]
    )
    neural_reranker = SearchReranker(neural_ranker)
    
    # Baseline Pipeline (BM25 Only)
    baseline_pipeline = RankingPipeline(retriever=bm25_retriever, reranker=None)
    baseline_metrics = evaluate_pipeline(
        "BM25 BASELINE", 
        baseline_pipeline, 
        mode="bm25", 
        queries=sample_queries, 
        qrels=qrels, 
        retrieval_k=retrieval_k, 
        top_k=final_k
    )
    
    # Neural Pipeline (BM25 + Cross Encoder)
    neural_pipeline = RankingPipeline(retriever=bm25_retriever, reranker=neural_reranker)
    neural_metrics = evaluate_pipeline(
        "NEURAL RERANKER", 
        neural_pipeline, 
        mode="hybrid", 
        queries=sample_queries, 
        qrels=qrels, 
        retrieval_k=retrieval_k, 
        top_k=final_k
    )
    
    # Calculate improvements
    ndcg_imp = ((neural_metrics['NDCG@10'] - baseline_metrics['NDCG@10']) / baseline_metrics['NDCG@10']) * 100 if baseline_metrics['NDCG@10'] > 0 else 0
    mrr_imp = ((neural_metrics['MRR@10'] - baseline_metrics['MRR@10']) / baseline_metrics['MRR@10']) * 100 if baseline_metrics['MRR@10'] > 0 else 0
    latency_cost = neural_metrics['Latency'] - baseline_metrics['Latency']
    
    print("\n==============================")
    print("BM25 BASELINE")
    print("==============================")
    print(f"NDCG@10: {baseline_metrics['NDCG@10']:.4f}")
    print(f"MRR@10:  {baseline_metrics['MRR@10']:.4f}")
    print(f"Recall@10: {baseline_metrics['Recall@10']:.4f}")
    print(f"Latency: {baseline_metrics['Latency']:.0f}ms\n")
    
    print("==============================")
    print("NEURAL RERANKER")
    print("==============================")
    print(f"NDCG@10: {neural_metrics['NDCG@10']:.4f}")
    print(f"MRR@10:  {neural_metrics['MRR@10']:.4f}")
    print(f"Recall@10: {neural_metrics['Recall@10']:.4f}")
    print(f"Latency: {neural_metrics['Latency']:.0f}ms\n")
    
    print("==============================")
    print("IMPROVEMENT")
    print("==============================")
    print(f"NDCG: +{ndcg_imp:.1f}%")
    print(f"MRR:  +{mrr_imp:.1f}%")
    print(f"Latency Cost: +{latency_cost:.0f}ms\n")

if __name__ == "__main__":
    run_comparison()
