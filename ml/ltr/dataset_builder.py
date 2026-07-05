import json
import time
import numpy as np
from pathlib import Path
import yaml
from collections import defaultdict
import argparse
from tqdm import tqdm
from elasticsearch import Elasticsearch

from backend.core.config import PROJECT_ROOT
from backend.retrieval.hybrid_search import HybridSearchEngine
from ml.ranking.neural_ranker import NeuralRanker
from ml.ranking.reranker import SearchReranker
from ml.ltr.features import LTRFeatureExtractor

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
LTR_DATA_DIR = DATA_DIR / "ltr"
LTR_DATA_DIR.mkdir(parents=True, exist_ok=True)

class LTRDatasetBuilder:
    def __init__(self, config_path: str = "configs/ltr_config.yaml"):
        with open(PROJECT_ROOT / config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.hybrid_search = HybridSearchEngine()
        
        # Initialize NeuralRank-v1 model
        with open(PROJECT_ROOT / "backend/config/ranking_config.yaml", "r") as f:
            ranking_config = yaml.safe_load(f)
            
        ranker_cfg = ranking_config["neural_ranker"]
        self.neural_ranker = NeuralRanker(
            model_name=ranker_cfg.get("model_path", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            device=ranker_cfg["device"],
            batch_size=ranker_cfg["batch_size"],
            max_length=ranker_cfg["max_length"],
            model_source=ranker_cfg.get("model_source", "local")
        )
        self.search_reranker = SearchReranker(self.neural_ranker)
        self.feature_extractor = LTRFeatureExtractor()
        self.es = Elasticsearch("http://localhost:9200")
        
    def _fetch_doc_from_es(self, doc_id: str):
        try:
            res = self.es.get(index="msmarco_passages", id=doc_id)
            return {
                "doc_id": doc_id,
                "text": res["_source"].get("text", "")
            }
        except Exception:
            return {"doc_id": doc_id, "text": ""}
            
    def build(self):
        print("Loading queries and qrels...")
        qrels = defaultdict(set)
        with open(PROCESSED_DIR / "qrels.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                if record["relevance_score"] > 0:
                    qrels[str(record["query_id"])].add(str(record["doc_id"]))
                    
        queries = []
        with open(PROCESSED_DIR / "queries.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                queries.append((str(record["query_id"]), record["query_text"]))
                
        if self.config.get("debug", {}).get("enabled", False):
            max_queries = self.config["debug"].get("max_queries", 100)
            queries = queries[:max_queries]
            print(f"Debug mode enabled. Processing {len(queries)} queries.")
            
        # Split train and val by Query ID (80/20)
        split_idx = int(len(queries) * 0.8)
        train_queries = queries[:split_idx]
        val_queries = queries[split_idx:]
        
        print("Processing training data...")
        train_stats = self._process_queries(train_queries, qrels, "train")
        
        print("Processing validation data...")
        val_stats = self._process_queries(val_queries, qrels, "val")
        
        # Generate Dataset Report
        report = {
            "total_queries": len(queries),
            "train_queries": len(train_queries),
            "validation_queries": len(val_queries),
            "training_samples": train_stats["samples"],
            "positive_documents": train_stats["positives"] + val_stats["positives"],
            "negative_documents": train_stats["negatives"] + val_stats["negatives"],
            "average_candidates_per_query": int((train_stats["samples"] + val_stats["samples"]) / max(1, len(queries))),
            "feature_count": len(self.feature_extractor.feature_names)
        }
        
        reports_dir = PROJECT_ROOT / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        with open(reports_dir / "ltr_dataset_report.json", "w") as f:
            json.dump(report, f, indent=4)
            
        print("\nDataset Summary:")
        print(json.dumps(report, indent=4))
        
    def _process_queries(self, queries, qrels, split_name):
        X, y, groups = [], [], []
        positives_count = 0
        negatives_count = 0
        
        # Support batching through checkpointing if needed, here we process sequentially but efficiently
        first_stage_k = self.config["candidates"].get("first_stage_candidates", 1000)
        
        for q_idx, (q_id, q_text) in enumerate(tqdm(queries, desc=f"Building {split_name} dataset")):
            if q_idx > 0 and q_idx % 100 == 0:
                print(f"Processing query: {q_idx} / {len(queries)} | Current samples: {len(X)}")
            # 1. Retrieve candidates using Hybrid Search
            hybrid_results = self.hybrid_search.search(q_text, top_k=first_stage_k)
            candidate_docs = {str(res["doc_id"]): res for res in hybrid_results}
            
            # 2. Add known positive qrels
            positives = qrels.get(q_id, set())
            for pos_id in positives:
                if pos_id not in candidate_docs:
                    # Fetch from ES
                    doc = self._fetch_doc_from_es(pos_id)
                    # Give it default retrieval scores
                    doc["bm25_score"] = 0.0
                    doc["vector_score"] = 0.0
                    doc["rrf_score"] = 0.0
                    doc["bm25_rank"] = 9999
                    doc["vector_rank"] = 9999
                    doc["hybrid_rank"] = 9999
                    candidate_docs[pos_id] = doc
                    
            candidate_list = list(candidate_docs.values())
            
            # 3. NeuralRank-v1 Reranking
            try:
                # We rank all candidates to get the neural features
                neural_results = self.search_reranker.rerank(q_text, candidate_list, top_k=len(candidate_list))
                # Add rank information
                for idx, res in enumerate(neural_results):
                    res["neural_rank"] = idx + 1
            except Exception as e:
                print(f"Neural ranking failed for query {q_id}: {e}")
                neural_results = candidate_list
                
            # 4. Extract features and labels
            group_size = 0
            
            # Batch feature extraction for optimized latency
            features_batch = self.feature_extractor.extract_batch(q_text, neural_results)
            
            for i, doc in enumerate(neural_results):
                features = features_batch[i]
                X.append(features)
                
                doc_id = str(doc["doc_id"])
                # Map to labels
                if doc_id in positives:
                    label = 3
                    positives_count += 1
                else:
                    label = 0
                    negatives_count += 1
                y.append(label)
                group_size += 1
                
            if group_size > 0:
                groups.append(group_size)
                
        # Save to disk
        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.int32)
        groups = np.array(groups, dtype=np.int32)
        
        np.save(LTR_DATA_DIR / f"{split_name}_features.npy", X)
        np.save(LTR_DATA_DIR / f"{split_name}_labels.npy", y)
        np.save(LTR_DATA_DIR / f"{split_name}_groups.npy", groups)
        
        print(f"Saved {split_name} split: {X.shape[0]} samples, {len(groups)} groups")
        
        return {
            "samples": X.shape[0],
            "positives": positives_count,
            "negatives": negatives_count
        }

if __name__ == "__main__":
    builder = LTRDatasetBuilder()
    builder.build()
