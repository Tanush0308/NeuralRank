import os
import json
import random
from pathlib import Path
from sentence_transformers import InputExample
from backend.core.logger import logger
from backend.core.config import PROJECT_ROOT
from ml.training.sampler import HardNegativeSampler, CrossEncoderHardNegativeMiner

class RankingDataset:
    def __init__(self, processed_dir: str = str(PROJECT_ROOT / "data" / "processed")):
        self.processed_dir = Path(processed_dir)
        self.train_file = self.processed_dir / "train_pairs.jsonl"
        self.val_file = self.processed_dir / "validation_pairs.jsonl"
        self.metadata_file = self.processed_dir / "training_cache_metadata.json"

    def _load_cached(self, file_path: Path) -> list[InputExample]:
        examples = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                examples.append(InputExample(texts=[data["query"], data["document"]], label=float(data["label"])))
        return examples

    def save_cache(self, examples: list[InputExample], file_path: Path):
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            for ex in examples:
                json.dump({"query": ex.texts[0], "document": ex.texts[1], "label": ex.label}, f)
                f.write("\n")

    def load_dataset(self, config: dict):
        metadata = {
            "strategy": "advanced-v2",
            "negatives_per_query": config["negative_sampling"]["negatives_per_query"],
            "bm25_pool_size": config["negative_sampling"]["bm25_pool_size"],
            "cross_encoder_mining": config["negative_sampling"]["use_cross_encoder_mining"],
            "max_samples": config["data"]["max_samples"]
        }
        
        if self.metadata_file.exists() and self.train_file.exists() and self.val_file.exists():
            with open(self.metadata_file, "r") as f:
                old_metadata = json.load(f)
                
            if old_metadata == metadata:
                logger.info("Found cached training data.\nLoading:\ntrain_pairs.jsonl\nvalidation_pairs.jsonl\nSkipping generation.")
                train = self._load_cached(self.train_file)
                val = self._load_cached(self.val_file)
                return train, val
            else:
                logger.info("Cache metadata mismatch. Regenerating...")
                if self.train_file.exists(): self.train_file.unlink()
                if self.val_file.exists(): self.val_file.unlink()
        else:
            logger.info("Cache not found.\nLoading MS MARCO processed files:")
            
        train_ex, val_ex = self._build_cache_and_load(config)
        
        # Save metadata
        with open(self.metadata_file, "w") as f:
            json.dump(metadata, f)
            
        return train_ex, val_ex
        
    def _build_cache_and_load(self, config: dict):
        qrels_file = self.processed_dir / "qrels.jsonl"
        queries_file = self.processed_dir / "queries.jsonl"
        passages_file = self.processed_dir / "passages.jsonl"
        
        if not (qrels_file.exists() and queries_file.exists() and passages_file.exists()):
            raise FileNotFoundError("Processed data not found! Please ensure Phase 1 data pipeline has been run.")
            
        qrels = {}
        with open(qrels_file, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                qid = str(record.get("query_id", record.get("id")))
                pid = str(record.get("passage_id", record.get("doc_id", record.get("id"))))
                rel = float(record.get("relevance", record.get("relevance_score", 0)))
                if rel > 0:
                    qrels[qid] = pid
        logger.info("qrels.jsonl loaded")
                    
        queries = {}
        with open(queries_file, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                qid = str(record.get("query_id", record.get("id")))
                text = record.get("query", record.get("query_text", record.get("text")))
                queries[qid] = text
        logger.info("queries.jsonl loaded")
                
        documents = {}
        with open(passages_file, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                pid = str(record.get("passage_id", record.get("doc_id", record.get("id"))))
                text = record.get("passage", record.get("text"))
                documents[pid] = text
        logger.info("passages.jsonl loaded")
                
        sampler = HardNegativeSampler()
        ce_miner = None
        if config["negative_sampling"]["use_cross_encoder_mining"]:
            ce_miner = CrossEncoderHardNegativeMiner(
                model_name=config["model"]["base_model"],
                batch_size=config.get("cross_encoder_mining", {}).get("batch_size", 64)
            )
        
        examples = []
        max_samples = config["data"]["max_samples"]
        count = 0
        
        total_negs_req = config["negative_sampling"]["negatives_per_query"]
        bm25_pool_size = config["negative_sampling"]["bm25_pool_size"]
        start_rank = config["negative_sampling"]["bm25_negative_start_rank"]
        end_rank = config["negative_sampling"]["bm25_negative_end_rank"]
        
        logger.info("Generating Advanced Hard Negatives...")
        
        doc_texts = list(documents.values())
        
        stats = {
            "queries": 0,
            "bm25_neg": 0,
            "ce_neg": 0,
            "easy_neg": 0
        }
        
        for qid, pos_doc_id in qrels.items():
            if count >= max_samples:
                break
                
            if qid not in queries or pos_doc_id not in documents:
                continue
                
            query = queries[qid]
            pos_doc = documents[pos_doc_id]
            
            # Positive
            examples.append(InputExample(texts=[query, pos_doc], label=1.0))
            
            # Negatives required
            ce_req = 1 if ce_miner else 0
            easy_req = 1 if config["negative_sampling"]["easy_negatives"] else 0
            bm25_req = total_negs_req - ce_req - easy_req
            
            # 1. CE Negative
            ce_scored_neg = None
            if ce_miner:
                # Get full BM25 pool for CE mining
                candidates = sampler.retriever.search(query, top_k=bm25_pool_size)
                candidate_texts = [c["text"] for c in candidates if str(c["doc_id"]) != str(pos_doc_id)]
                
                ce_negs = ce_miner.mine_negatives(query, candidate_texts, top_k=ce_req)
                for neg in ce_negs:
                    examples.append(InputExample(texts=[query, neg], label=0.0))
                    ce_scored_neg = neg
                    stats["ce_neg"] += 1
            
            # 2. BM25 Hard Negatives
            bm25_hard_pool = sampler.generate_bm25_hard_negatives(query, pos_doc_id, pool_size=bm25_pool_size, start_rank=start_rank, end_rank=end_rank)
            if ce_scored_neg and ce_scored_neg in bm25_hard_pool:
                bm25_hard_pool.remove(ce_scored_neg) # Avoid duplicate
                
            random.shuffle(bm25_hard_pool)
            for neg in bm25_hard_pool[:bm25_req]:
                examples.append(InputExample(texts=[query, neg], label=0.0))
                stats["bm25_neg"] += 1
                
            # 3. Easy Random Negative
            for _ in range(easy_req):
                easy_neg = random.choice(doc_texts)
                examples.append(InputExample(texts=[query, easy_neg], label=0.0))
                stats["easy_neg"] += 1
                
            count += 1
            stats["queries"] += 1
            
        logger.info(f"Queries processed: {stats['queries']}")
        logger.info(f"BM25 hard negatives: {stats['bm25_neg']}")
        logger.info(f"CrossEncoder negatives: {stats['ce_neg']}")
        logger.info(f"Easy negatives: {stats['easy_neg']}")
        logger.info(f"Total pairs: {len(examples)}")
        
        # Split
        split_idx = int(len(examples) * config["data"]["train_split"])
        train_ex = examples[:split_idx]
        val_ex = examples[split_idx:]
        
        logger.info("Saving cache:\ntrain_pairs.jsonl\nvalidation_pairs.jsonl")
        self.save_cache(train_ex, self.train_file)
        self.save_cache(val_ex, self.val_file)
        
        return train_ex, val_ex
