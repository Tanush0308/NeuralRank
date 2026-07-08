import os
import numpy as np
from typing import List
from backend.core.logger import logger
from backend.core.config import PROJECT_ROOT

class ONNXNeuralRanker:
    """
    ONNX-based NeuralRanker compatible with the original PyTorch NeuralRanker API.
    Provides faster inference for production environments.
    """
    _instance = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_name: str = None, batch_size: int = 32, max_length: int = 256):
        if getattr(self, "_initialized", False):
            return
            
        import onnxruntime as ort
        from transformers import AutoTokenizer
        import os
        
        self.batch_size = batch_size
        self.max_length = max_length
        self.model_dir = PROJECT_ROOT / "models/onnx"
        self.onnx_path = self.model_dir / "neuralrank.onnx"
        
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {self.onnx_path}. Please run onnx_export.py")
            
        logger.info(f"Loading ONNX NeuralRanker from {self.onnx_path}")
        
        # Build optimized session options
        sess_opts = ort.SessionOptions()
        # Enable all graph-level optimizations (constant folding, node fusion, etc.)
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Reuse memory buffers across runs — reduces allocation overhead
        sess_opts.enable_mem_pattern = True
        sess_opts.enable_mem_reuse = True
        # Use all logical CPU cores for parallelism
        num_threads = os.cpu_count() or 4
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = 1  # Single-request sequential execution
        # Sequential mode is faster for single-batch CPU inference
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        
        # Determine execution providers (CUDA if available, else CPU)
        available = ort.get_available_providers()
        if 'CUDAExecutionProvider' in available:
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            logger.info(f"ONNX: Using CUDA execution provider")
        else:
            providers = ['CPUExecutionProvider']
            logger.info(f"ONNX: Using CPU execution provider with {num_threads} threads")
            
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=sess_opts, providers=providers)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        
        self._initialized = True

    def batch_score(self, query: str, documents: List[str]) -> List[float]:
        """Compatible with NeuralRanker.batch_score"""
        scores = []
        for i in range(0, len(documents), self.batch_size):
            batch_docs = documents[i:i + self.batch_size]
            batch_queries = [query] * len(batch_docs)
            
            inputs = self.tokenizer(
                batch_queries,
                batch_docs,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np"
            )
            
            ort_inputs = {
                "input_ids": inputs["input_ids"].astype(np.int64),
                "attention_mask": inputs["attention_mask"].astype(np.int64),
            }
            if "token_type_ids" in inputs:
                ort_inputs["token_type_ids"] = inputs["token_type_ids"].astype(np.int64)
                
            ort_outs = self.session.run(None, ort_inputs)
            # Cross-encoder typically returns (batch_size, 1) logits
            batch_scores = ort_outs[0].flatten().tolist()
            scores.extend(batch_scores)
            
        return scores
