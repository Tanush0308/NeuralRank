import json
import time
from pathlib import Path
import yaml
import sys

from backend.core.config import PROJECT_ROOT
from ml.evaluation.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from backend.retrieval.bm25 import BM25Retriever
from ml.ranking.neural_ranker import NeuralRanker
from ml.ranking.reranker import SearchReranker
from backend.services.ranking_pipeline import RankingPipeline

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "experiments" / "reports"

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
        "NDCG@10": round(ndcg_at_k(all_results, qrels, k=10), 4),
        "MRR@10": round(mrr_at_k(all_results, qrels, k=10), 4),
        "Recall@10": round(recall_at_k(all_results, qrels, k=10), 4),
        "Latency": round(sum(latencies) / len(latencies), 0)
    }
    
    return metrics

def run_ablation_study():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    
    print("Loading evaluation data...")
    qrels = load_qrels()
    queries = load_queries()
    
    # We use a reasonable sample for the ablation to keep time manageable, but using real queries
    sample_size = min(200, len(queries))
    sample_queries = queries[:sample_size]
    print(f"Running Ablation on {sample_size} queries\n")
    
    config = load_config()
    retrieval_k = config["retrieval"]["candidate_count"]
    final_k = config["retrieval"]["final_results"]
    ranker_cfg = config["neural_ranker"]
    
    print("Initializing components...")
    bm25_retriever = BM25Retriever()
    
    base_ranker = NeuralRanker(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        device=ranker_cfg["device"],
        batch_size=ranker_cfg["batch_size"],
        max_length=ranker_cfg["max_length"],
        model_source="huggingface"
    )
    base_reranker = SearchReranker(base_ranker)
    
    custom_ranker = NeuralRanker(
        model_name=ranker_cfg.get("model_path", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        device=ranker_cfg["device"],
        batch_size=ranker_cfg["batch_size"],
        max_length=ranker_cfg["max_length"],
        model_source=ranker_cfg.get("model_source", "local")
    )
    custom_reranker = SearchReranker(custom_ranker)
    
    # 1. BM25 Only
    bm25_pipeline = RankingPipeline(retriever=bm25_retriever, reranker=None)
    bm25_metrics = evaluate_pipeline(
        "BM25 BASELINE", bm25_pipeline, "bm25", sample_queries, qrels, retrieval_k, final_k
    )
    
    # 2. MiniLM Base
    minilm_pipeline = RankingPipeline(retriever=bm25_retriever, reranker=base_reranker)
    minilm_metrics = evaluate_pipeline(
        "MiniLM BASE", minilm_pipeline, "hybrid", sample_queries, qrels, retrieval_k, final_k
    )
    
    # 3. NeuralRank-v1-final
    neuralrank_pipeline = RankingPipeline(retriever=bm25_retriever, reranker=custom_reranker)
    neuralrank_metrics = evaluate_pipeline(
        "NeuralRank-v1", neuralrank_pipeline, "hybrid", sample_queries, qrels, retrieval_k, final_k
    )
    
    print("\n====================================")
    print("ABLATION STUDY")
    print("====================================")
    print(f"{'SYSTEM':<20} {'MRR':<8} {'NDCG':<8} {'Recall':<8} {'Latency':<8}")
    print(f"{'BM25':<20} {bm25_metrics['MRR@10']:<8.4f} {bm25_metrics['NDCG@10']:<8.4f} {bm25_metrics['Recall@10']:<8.4f} {bm25_metrics['Latency']:<8.0f}")
    print(f"{'MiniLM':<20} {minilm_metrics['MRR@10']:<8.4f} {minilm_metrics['NDCG@10']:<8.4f} {minilm_metrics['Recall@10']:<8.4f} {minilm_metrics['Latency']:<8.0f}")
    print(f"{'NeuralRank-v1':<20} {neuralrank_metrics['MRR@10']:<8.4f} {neuralrank_metrics['NDCG@10']:<8.4f} {neuralrank_metrics['Recall@10']:<8.4f} {neuralrank_metrics['Latency']:<8.0f}")
    
    report = {
        "BM25": bm25_metrics,
        "MiniLM": minilm_metrics,
        "NeuralRank-v1": neuralrank_metrics
    }
    
    report_path = REPORTS_DIR / "ablation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
        
    print(f"\nAblation report saved to {report_path}")

if __name__ == "__main__":
    run_ablation_study()
