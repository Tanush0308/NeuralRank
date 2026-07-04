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
    
def evaluate_pipeline(name: str, pipeline: RankingPipeline, queries: list, qrels: dict, retrieval_k: int, top_k: int):
    print(f"Evaluating {name}...")
    
    all_results = []
    latencies = []
    
    for query_id, query_text in queries:
        start = time.time()
        results = pipeline.search(
            query=query_text,
            ranking_mode="hybrid",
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
        "Latency": sum(latencies) / len(latencies) if latencies else 0
    }
    
    return metrics

def run_comparison():
    print("Loading evaluation data...")
    try:
        qrels = load_qrels()
        queries = load_queries()
    except Exception as e:
        print(f"Error loading evaluation data: {e}")
        return
    
    sample_size = min(100, len(queries))
    sample_queries = queries[:sample_size]
    print(f"Benchmarking {sample_size} queries\n")
    
    config = load_config()
    retrieval_k = config["retrieval"]["candidate_count"]
    final_k = config["retrieval"]["final_results"]
    ranker_cfg = config["neural_ranker"]
    
    bm25_retriever = BM25Retriever()
    
    # 1. Base MiniLM
    base_ranker = NeuralRanker(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        device=ranker_cfg["device"],
        batch_size=ranker_cfg["batch_size"],
        max_length=ranker_cfg["max_length"],
        model_source="huggingface"
    )
    base_reranker = SearchReranker(base_ranker)
    base_pipeline = RankingPipeline(retriever=bm25_retriever, reranker=base_reranker)
    base_metrics = evaluate_pipeline("BASE MINILM", base_pipeline, sample_queries, qrels, retrieval_k, final_k)
    
    # 2. NeuralRank-v1
    tuned_ranker = NeuralRanker(
        model_name="models/checkpoints/neuralrank-v1",
        device=ranker_cfg["device"],
        batch_size=ranker_cfg["batch_size"],
        max_length=ranker_cfg["max_length"],
        model_source="local"
    )
    tuned_reranker = SearchReranker(tuned_ranker)
    tuned_pipeline = RankingPipeline(retriever=bm25_retriever, reranker=tuned_reranker)
    tuned_metrics = evaluate_pipeline("NEURALRANK V1", tuned_pipeline, sample_queries, qrels, retrieval_k, final_k)
    
    ndcg_imp = ((tuned_metrics['NDCG@10'] - base_metrics['NDCG@10']) / base_metrics['NDCG@10']) * 100 if base_metrics['NDCG@10'] > 0 else 0
    mrr_imp = ((tuned_metrics['MRR@10'] - base_metrics['MRR@10']) / base_metrics['MRR@10']) * 100 if base_metrics['MRR@10'] > 0 else 0
    
    print("\n===========================")
    print("BASE MINILM")
    print("===========================")
    print(f"MRR: {base_metrics['MRR@10']:.3f}")
    print(f"NDCG: {base_metrics['NDCG@10']:.3f}")
    print(f"Latency: {base_metrics['Latency']:.0f}ms\n")
    
    print("===========================")
    print("NEURALRANK V1")
    print("===========================")
    print(f"MRR: {tuned_metrics['MRR@10']:.3f}")
    print(f"NDCG: {tuned_metrics['NDCG@10']:.3f}")
    print(f"Latency: {tuned_metrics['Latency']:.0f}ms\n")
    
    print("===========================")
    print("IMPROVEMENT")
    print("===========================")
    print(f"MRR: +{mrr_imp:.1f}%")
    print(f"NDCG: +{ndcg_imp:.1f}%\n")
    
if __name__ == "__main__":
    run_comparison()
