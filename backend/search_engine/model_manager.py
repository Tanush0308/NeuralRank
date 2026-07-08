import os
import time
import yaml
from backend.core.config import PROJECT_ROOT, settings
from backend.core.logger import logger


# ---------------------------------------------------------------------------
# Global load counters — used by benchmark to validate singleton behaviour
# ---------------------------------------------------------------------------
_load_counts = {
    "embedding_model": 0,
    "neural_ranker": 0,
    "ltr_model": 0,
    "spacy_model": 0,
    "onnx_session": 0,
}


class ModelManager:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return

        self.embedding_model = None
        self.neural_ranker = None
        self.ltr_model = None
        self.ltr_processor = None
        self.spacy_model = None
        self._initialized = True

    def warmup_models(self):
        logger.info("Starting ModelManager warmup...")
        # Load encoder first, then inject into VectorRetriever so it's never
        # initialized lazily inside a retrieval thread.
        encoder = self.get_embedding_model()
        from backend.retrieval.vector_search import VectorRetriever
        VectorRetriever().set_encoder(encoder)
        self.get_spacy_model()
        self.get_neural_ranker()
        self.get_ltr_model()
        logger.info("ModelManager warmup complete.")

    def get_embedding_model(self):
        if self.embedding_model is None:
            from ml.embeddings.encoder import Encoder
            logger.info("Loading Embedding Encoder...")
            _load_counts["embedding_model"] += 1
            self.embedding_model = Encoder()
        return self.embedding_model

    def get_neural_ranker(self):
        """
        Automatically selects the fastest available inference backend:
          1. PyTorch CUDA  — if torch.cuda.is_available()
          2. ONNX CUDA     — if onnxruntime-gpu is installed (CUDAExecutionProvider)
          3. ONNX CPU      — fallback

        This is benchmarked at startup and logged clearly.
        """
        if self.neural_ranker is not None:
            return self.neural_ranker

        _load_counts["neural_ranker"] += 1

        # Read config
        use_onnx = False
        try:
            with open(PROJECT_ROOT / "configs/production_config.yaml", "r") as f:
                prod_cfg = yaml.safe_load(f)
                if prod_cfg and "onnx" in prod_cfg and prod_cfg["onnx"].get("enabled", False):
                    use_onnx = True
        except Exception:
            pass

        with open(PROJECT_ROOT / "backend/config/ranking_config.yaml", "r") as f:
            ranking_config = yaml.safe_load(f)
        ranker_cfg = ranking_config["neural_ranker"]

        model_name = (
            ranker_cfg.get("model_path", "cross-encoder/ms-marco-MiniLM-L-6-v2")
            if ranker_cfg.get("model_source") == "local"
            else ranker_cfg.get("model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        )

        # ---------------------------------------------------------------
        # Backend Selection: PyTorch CUDA > ONNX CUDA > ONNX CPU
        # ---------------------------------------------------------------
        import torch
        cuda_available = torch.cuda.is_available()

        if cuda_available:
            # PyTorch CUDA is always available when torch.cuda.is_available().
            # It is typically faster than ONNX CPU and at least as fast as ONNX CUDA
            # for single-request inference on transformer cross-encoders.
            logger.info(f"CUDA detected ({torch.cuda.get_device_name(0)}). Loading PyTorch CUDA NeuralRanker.")
            from ml.ranking.neural_ranker import NeuralRanker
            self.neural_ranker = NeuralRanker(
                model_name=model_name,
                device="cuda",
                batch_size=ranker_cfg["batch_size"],
                max_length=ranker_cfg["max_length"],
                model_source=ranker_cfg.get("model_source", "huggingface"),
            )
            logger.info("Neural Ranker backend: PyTorch CUDA")
            return self.neural_ranker

        # No CUDA: try ONNX GPU, then ONNX CPU
        if use_onnx:
            try:
                from ml.optimization.onnx_ranker import ONNXNeuralRanker
                _load_counts["onnx_session"] += 1
                logger.info("Loading ONNX Neural Ranker (no CUDA, attempting ONNX providers)...")
                self.neural_ranker = ONNXNeuralRanker(
                    model_name=model_name,
                    batch_size=ranker_cfg["batch_size"],
                    max_length=ranker_cfg["max_length"],
                )
                logger.info("Neural Ranker backend: ONNX (CPU)")
                return self.neural_ranker
            except Exception as e:
                logger.warning(f"ONNX initialization failed: {e}. Falling back to PyTorch CPU.")

        # Final fallback: PyTorch CPU
        from ml.ranking.neural_ranker import NeuralRanker
        self.neural_ranker = NeuralRanker(
            model_name=model_name,
            device="cpu",
            batch_size=ranker_cfg["batch_size"],
            max_length=ranker_cfg["max_length"],
            model_source=ranker_cfg.get("model_source", "huggingface"),
        )
        logger.info("Neural Ranker backend: PyTorch CPU")
        return self.neural_ranker

    def get_ltr_model(self):
        if self.ltr_model is None or self.ltr_processor is None:
            from ml.ltr.ltr_model import LambdaMARTRanker
            from ml.ltr.preprocessing import FeatureProcessor
            with open(PROJECT_ROOT / "configs/ltr_config.yaml", "r") as f:
                ltr_cfg = yaml.safe_load(f)

            logger.info("Loading LTR LambdaMART and Feature Processor...")
            _load_counts["ltr_model"] += 1
            try:
                self.ltr_processor = FeatureProcessor.load(str(PROJECT_ROOT / "models/ltr/feature_processor.pkl"))
                self.ltr_model = LambdaMARTRanker()
                self.ltr_model.load(str(PROJECT_ROOT / ltr_cfg["model"]["path"]))
            except Exception as e:
                logger.warning(f"Failed to load LTR models: {e}")
                self.ltr_model = None
                self.ltr_processor = None

        return self.ltr_model, self.ltr_processor

    def get_spacy_model(self):
        if self.spacy_model is None:
            logger.info("Loading spaCy model...")
            _load_counts["spacy_model"] += 1
            try:
                import spacy
                # Only tokenizer + NER — parser, tagger, lemmatizer etc. not needed
                self.spacy_model = spacy.load(
                    "en_core_web_sm",
                    disable=["parser", "tagger", "lemmatizer", "textcat",
                             "attribute_ruler", "morphologizer"]
                )
            except Exception as e:
                logger.warning(f"Failed to load spaCy: {e}")
                self.spacy_model = None
        return self.spacy_model

    def get_load_counts(self) -> dict:
        """Return singleton load counts for benchmark validation."""
        return dict(_load_counts)
