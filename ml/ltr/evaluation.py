import json
import time
from pathlib import Path
import yaml

from backend.core.config import PROJECT_ROOT
from ml.evaluation.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from backend.retrieval.bm25 import BM25Retriever
from backend.retrieval.vector_search import VectorRetriever
from backend.retrieval.hybrid_search import HybridSearchEngine
from ml.ranking.neural_ranker import NeuralRanker
from ml.ranking.reranker import SearchReranker
from backend.services.ranking_pipeline import RankingPipeline
from ml.ltr.inference import LTRSearchRanker

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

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

def evaluate_retriever(name: str, retriever, queries: list, qrels: dict, top_k: int = 100):
    print(f"Evaluating {name}...")
    all_results = []
    latencies = []
    
    for query_id, query_text in queries:
        start = time.time()
        results = retriever.search(query_text, top_k=top_k)
        latency = (time.time() - start) * 1000
        latencies.append(latency)
        
        retrieved_docs = [str(doc["doc_id"]) for doc in results]
        all_results.append((query_id, retrieved_docs))
        
    metrics = {
        "NDCG@10": round(ndcg_at_k(all_results, qrels, k=10), 4),
        "MRR@10": round(mrr_at_k(all_results, qrels, k=10), 4),
        "Recall@100": round(recall_at_k(all_results, qrels, k=100), 4),
        "Latency": round(sum(latencies) / len(latencies), 0)
    }
    return metrics

def evaluate_pipeline(name: str, pipeline, queries: list, qrels: dict, is_ltr: bool = False, retrieval_k: int = 100, top_k: int = 100):
    print(f"Evaluating {name}...")
    all_results = []
    latencies = []
    
    for query_id, query_text in queries:
        start = time.time()
        
        if is_ltr:
            results = pipeline.search(query=query_text)
        else:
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
        "NDCG@10": round(ndcg_at_k(all_results, qrels, k=10), 4),
        "MRR@10": round(mrr_at_k(all_results, qrels, k=10), 4),
        "Recall@100": round(recall_at_k(all_results, qrels, k=100), 4),
        "Latency": round(sum(latencies) / len(latencies), 0)
    }
    return metrics

def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    
    print("Loading evaluation data...")
    qrels = load_qrels()
    queries = load_queries()
    
    # Use a sample for quick evaluation
    sample_size = min(200, len(queries))
    sample_queries = queries[:sample_size]
    print(f"Running evaluation on {sample_size} queries\n")
    
    with open(PROJECT_ROOT / "backend/config/ranking_config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    retrieval_k = config["retrieval"]["candidate_count"]
    final_k = config["retrieval"]["final_results"]
    ranker_cfg = config["neural_ranker"]
    
    print("Initializing components...")
    bm25_retriever = BM25Retriever()
    vector_retriever = VectorRetriever()
    
    custom_ranker = NeuralRanker(
        model_name=ranker_cfg.get("model_path", "cross-encoder/ms-marco-MiniLM-L-6-v2") if ranker_cfg.get("model_source") == "local" else ranker_cfg.get("model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        device=ranker_cfg["device"],
        batch_size=ranker_cfg["batch_size"],
        max_length=ranker_cfg["max_length"],
        model_source=ranker_cfg.get("model_source", "local")
    )
    custom_reranker = SearchReranker(custom_ranker)
    
    neuralrank_pipeline = RankingPipeline(retriever=bm25_retriever, reranker=custom_reranker)
    ltr_pipeline = LTRSearchRanker()
    
    bm25_metrics = evaluate_retriever("BM25", bm25_retriever, sample_queries, qrels, top_k=100)
    dense_metrics = evaluate_retriever("Dense Retrieval", vector_retriever, sample_queries, qrels, top_k=100)
    neuralrank_metrics = evaluate_pipeline("NeuralRank-v1", neuralrank_pipeline, sample_queries, qrels, is_ltr=False, retrieval_k=retrieval_k, top_k=100)
    ltr_metrics = evaluate_pipeline("NeuralRank-LTR", ltr_pipeline, sample_queries, qrels, is_ltr=True)
    
    print("\n========================================================")
    print("LTR EVALUATION COMPARISON")
    print("========================================================")
    print(f"{'SYSTEM':<20} {'MRR@10':<8} {'NDCG@10':<8} {'Recall@100':<12} {'Latency (ms)':<10}")
    print(f"{'BM25':<20} {bm25_metrics['MRR@10']:<8.4f} {bm25_metrics['NDCG@10']:<8.4f} {bm25_metrics['Recall@100']:<12.4f} {bm25_metrics['Latency']:<10.0f}")
    print(f"{'Dense Retrieval':<20} {dense_metrics['MRR@10']:<8.4f} {dense_metrics['NDCG@10']:<8.4f} {dense_metrics['Recall@100']:<12.4f} {dense_metrics['Latency']:<10.0f}")
    print(f"{'NeuralRank-v1':<20} {neuralrank_metrics['MRR@10']:<8.4f} {neuralrank_metrics['NDCG@10']:<8.4f} {neuralrank_metrics['Recall@100']:<12.4f} {neuralrank_metrics['Latency']:<10.0f}")
    print(f"{'NeuralRank-LTR':<20} {ltr_metrics['MRR@10']:<8.4f} {ltr_metrics['NDCG@10']:<8.4f} {ltr_metrics['Recall@100']:<12.4f} {ltr_metrics['Latency']:<10.0f}")
    
    report = {
        "bm25": bm25_metrics,
        "dense": dense_metrics,
        "neuralrank": neuralrank_metrics,
        "ltr": ltr_metrics
    }
    
    report_path = REPORTS_DIR / "ltr_evaluation.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
        
    print(f"\nEvaluation report saved to {report_path}")

if __name__ == "__main__":
    main()
