import yaml
import numpy as np
from pathlib import Path

from backend.core.config import PROJECT_ROOT
from backend.core.logger import logger
from backend.retrieval.hybrid_search import HybridSearchEngine
from ml.ranking.neural_ranker import NeuralRanker
from ml.ranking.reranker import SearchReranker
from ml.ltr.features import LTRFeatureExtractor
from ml.ltr.ltr_model import LambdaMARTRanker
from ml.ltr.preprocessing import FeatureProcessor

class LTRSearchRanker:
    def __init__(self, config_path="configs/ltr_config.yaml"):
        with open(PROJECT_ROOT / config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.hybrid_search = HybridSearchEngine()
        
        with open(PROJECT_ROOT / "backend/config/ranking_config.yaml", "r") as f:
            ranking_config = yaml.safe_load(f)
            
        ranker_cfg = ranking_config["neural_ranker"]
        self.neural_ranker = NeuralRanker(
            model_name=ranker_cfg.get("model_path", "cross-encoder/ms-marco-MiniLM-L-6-v2") if ranker_cfg.get("model_source") == "local" else ranker_cfg.get("model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            device=ranker_cfg["device"],
            batch_size=ranker_cfg["batch_size"],
            max_length=ranker_cfg["max_length"],
            model_source=ranker_cfg.get("model_source", "huggingface")
        )
        self.search_reranker = SearchReranker(self.neural_ranker)
        self.feature_extractor = LTRFeatureExtractor()
        
        try:
            self.processor = FeatureProcessor.load(str(PROJECT_ROOT / "models/ltr/feature_processor.pkl"))
            self.lambdamart = LambdaMARTRanker()
            self.lambdamart.load(str(PROJECT_ROOT / self.config["model"]["path"]))
        except Exception as e:
            logger.warning(f"Failed to load LTR model or processor: {e}")
            self.processor = None
            self.lambdamart = None

    def search(self, query: str):
        first_stage_k = self.config["candidates"].get("first_stage_candidates", 1000)
        rerank_k = self.config["candidates"].get("rerank_candidates", 100)
        ltr_k = self.config["candidates"].get("ltr_candidates", 100)
        
        # 1. Retrieve candidates
        try:
            candidates = self.hybrid_search.search(query, top_k=first_stage_k)
            candidates = candidates[:rerank_k]
        except Exception as e:
            logger.error(f"Hybrid search failed: {e}")
            return []
            
        # 2. Neural ranking
        try:
            neural_results = self.search_reranker.rerank(query, candidates, top_k=rerank_k)
            for idx, res in enumerate(neural_results):
                res["neural_rank"] = idx + 1
        except Exception as e:
            logger.error(f"Neural ranking failed: {e}")
            return candidates
            
        # 3. LTR Extraction and Prediction
        try:
            if self.lambdamart is None or self.processor is None:
                raise ValueError("LTR Model not loaded.")
                
            # Batch feature extraction for optimized latency
            X = self.feature_extractor.extract_batch(query, neural_results)
            
            for i, doc in enumerate(neural_results):
                doc["features"] = X[i].tolist()
                
            if len(X) == 0:
                return neural_results
                
            import numpy as np
            import pandas as pd
            
            X_arr = np.array(X, dtype=np.float32)
            X_arr = self.processor.transform(X_arr)
            
            X_df = pd.DataFrame(X_arr, columns=self.feature_extractor.feature_names)
            
            ltr_scores = self.lambdamart.predict(X_df)
            
            for i, doc in enumerate(neural_results):
                doc["ltr_score"] = float(ltr_scores[i])
                
            # 4. Sort by LTR score
            final_results = sorted(neural_results, key=lambda x: x["ltr_score"], reverse=True)
            return final_results[:ltr_k]
            
        except Exception as e:
            logger.error(f"LTR prediction failed: {e}. Falling back to NeuralRank-v1.")
            return neural_results[:ltr_k]
