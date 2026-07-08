import argparse
import json
import re
import yaml

from .normalizer import QueryNormalizer
from .spell_corrector import SpellCorrector
from .expansion import QueryExpander
from .intent_classifier import IntentClassifier
from .entity_extractor import EntityExtractor
from .difficulty_predictor import QueryDifficultyPredictor
from .query_features import QueryFeatureExtractor
from .cache import QueryCache


# ---------------------------------------------------------------------------
# Lightweight noise classifier (runs before expensive pipeline stages)
# ---------------------------------------------------------------------------

def _classify_query_noise(query: str, spell_corrector) -> str:
    """
    Classify a query as 'CLEAN', 'MINOR_NOISE', or 'MAJOR_NOISE'.
    Uses a fast word-level SymSpell lookup to count words needing correction.
    Falls back to 'CLEAN' if the spell corrector is unavailable.
    """
    if spell_corrector is None:
        return "CLEAN"

    try:
        from symspellpy import Verbosity
        words = re.findall(r"[a-zA-Z]+", query)
        if not words:
            return "CLEAN"

        correction_count = 0
        sym_spell = getattr(spell_corrector, "sym_spell", None)
        if sym_spell is None:
            return "CLEAN"

        for word in words:
            if len(word) <= 3:
                continue
                
            # If word is perfectly valid, it's not noise
            exact = sym_spell.lookup(word.lower(), Verbosity.TOP, max_edit_distance=0)
            if exact:
                continue
                
            # OOV word. Only call it noise if there's a highly confident, very common suggestion
            suggestions = sym_spell.lookup(
                word.lower(), Verbosity.CLOSEST,
                max_edit_distance=1, include_unknown=False
            )
            
            if suggestions and suggestions[0].distance == 1 and suggestions[0].count > 10000:
                correction_count += 1

        if correction_count == 0:
            return "CLEAN"
        elif correction_count == 1:
            return "MINOR_NOISE"
        else:
            return "MAJOR_NOISE"
    except Exception:
        return "CLEAN"


class QueryIntelligencePipeline:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, config_path="configs/query_config.yaml"):
        if getattr(self, "_initialized", False):
            return
            
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.normalizer = QueryNormalizer() if self.config.get("normalizer", {}).get("enabled", True) else None
        
        spell_config = self.config.get("spell", {})
        self.spell_corrector = SpellCorrector(threshold=spell_config.get("threshold", 0.8)) if spell_config.get("enabled", True) else None
        
        self.expander = QueryExpander() if self.config.get("expansion", {}).get("enabled", True) else None
        self.intent_classifier = IntentClassifier() if self.config.get("intent", {}).get("enabled", True) else None
        self.entity_extractor = EntityExtractor() if self.config.get("entities", {}).get("enabled", True) else None
        self.difficulty_predictor = QueryDifficultyPredictor() if self.config.get("difficulty", {}).get("enabled", True) else None
        self.feature_extractor = QueryFeatureExtractor()
        
        self.cache = QueryCache(config_path)
        self._run_pipeline_cached = self.cache.get_cached_func(self._run_pipeline)
        self._initialized = True

    def analyze(self, query: str) -> dict:
        return self._run_pipeline_cached(query)

    def _run_pipeline(self, query: str) -> dict:
        import time
        result = {
            "original_query": query,
            "optimized_query": query,
            "corrected": False,
            "intent": "UNKNOWN",
            "entities": [],
            "difficulty": "UNKNOWN",
            "expanded_queries": [],
            "query_confidence": 1.0,
            "features": [],
            "noise_level": "CLEAN",
            "timing": {}
        }
        
        current_query = query
        spell_res = {}

        # ---------------------------------------------------------------
        # Step 0: Fast noise classification — determines adaptive path
        # ---------------------------------------------------------------
        t0 = time.time()
        noise_level = _classify_query_noise(query, self.spell_corrector)
        result["noise_level"] = noise_level
        result["timing"]["NoiseClassification"] = int((time.time() - t0) * 1000)

        # ---------------------------------------------------------------
        # Step 1: Normalize — ALWAYS run basic whitespace normalization
        # For CLEAN queries skip heavy Unicode normalization (just strip)
        # ---------------------------------------------------------------
        if self.normalizer:
            t0 = time.time()
            if noise_level == "CLEAN":
                # Lightweight: collapse whitespace only
                current_query = " ".join(query.split())
                result["optimized_query"] = current_query
            else:
                norm_res = self.normalizer.normalize(current_query)
                current_query = norm_res["normalized_query"]
                result["optimized_query"] = current_query
            result["timing"]["Normalization"] = int((time.time() - t0) * 1000)

        # ---------------------------------------------------------------
        # Step 2: Spell Correction — SKIP for CLEAN queries
        # This is the key fix for the ranking quality regression
        # ---------------------------------------------------------------
        if self.spell_corrector and noise_level != "CLEAN":
            t0 = time.time()
            spell_res = self.spell_corrector.correct(current_query)
            current_query = spell_res["corrected_query"]
            result["optimized_query"] = current_query
            result["query_confidence"] = spell_res["confidence"]
            result["corrected"] = bool(spell_res.get("corrections"))
            result["timing"]["Spell"] = int((time.time() - t0) * 1000)
        else:
            result["timing"]["Spell"] = 0  # Skipped

        # ---------------------------------------------------------------
        # Step 3: Entity Extraction — run always (fast with NER-only spaCy)
        # ---------------------------------------------------------------
        if self.entity_extractor:
            t0 = time.time()
            ent_res = self.entity_extractor.extract(current_query)
            result["entities"] = ent_res["entities"]
            result["timing"]["Entities"] = int((time.time() - t0) * 1000)
            
        # ---------------------------------------------------------------
        # Step 4: Intent Detection
        # ---------------------------------------------------------------
        if self.intent_classifier:
            t0 = time.time()
            intent_res = self.intent_classifier.classify(current_query)
            result["intent"] = intent_res["intent"]
            result["timing"]["Intent"] = int((time.time() - t0) * 1000)
            
        # ---------------------------------------------------------------
        # Step 5: Difficulty Prediction
        # ---------------------------------------------------------------
        if self.difficulty_predictor:
            t0 = time.time()
            diff_res = self.difficulty_predictor.predict(current_query, len(result["entities"]))
            result["difficulty"] = diff_res["difficulty"]
            result["difficulty_score"] = diff_res["score"]
            result["timing"]["Difficulty"] = int((time.time() - t0) * 1000)
            
        # ---------------------------------------------------------------
        # Calculate Query Confidence Score
        # ---------------------------------------------------------------
        confidence = 1.0
        if result["original_query"] != result["optimized_query"]:
            confidence -= 0.10
        word_count = len(result["optimized_query"].split())
        if word_count == 1:
            confidence -= 0.30
        elif word_count == 2:
            confidence -= 0.15
        if len(result["entities"]) == 0:
            confidence -= 0.10
        if result["intent"] == "UNKNOWN":
            confidence -= 0.15
        if result["difficulty"] == "HARD":
            confidence -= 0.05
        if self.spell_corrector and "corrections" in spell_res:
            if len(spell_res["corrections"]) >= 2:
                confidence -= 0.05
        confidence = max(0.0, min(1.0, confidence))
        result["query_confidence"] = round(confidence, 2)

        # ---------------------------------------------------------------
        # Step 6: Query Expansion — ONLY run when genuinely ambiguous/noisy
        # CLEAN queries: skip entirely (preserves ranking quality)
        # MINOR_NOISE: skip (corrected query is sufficient)
        # MAJOR_NOISE or low confidence: run expansion
        # ---------------------------------------------------------------
        should_expand = (
            noise_level == "MAJOR_NOISE"
            or result["corrected"]
            or confidence < 0.5
            or word_count <= 1
        )
        
        if self.expander and should_expand:
            t0 = time.time()
            max_exp = self.config.get("expansion", {}).get("max_expansions", 5)
            exp_res = self.expander.expand(current_query, max_expansions=max_exp)
            result["expanded_queries"] = exp_res["expanded_queries"]
            result["timing"]["Expansion"] = int((time.time() - t0) * 1000)
        else:
            result["timing"]["Expansion"] = 0  # Skipped

        # ---------------------------------------------------------------
        # Step 7: Feature Generation
        # ---------------------------------------------------------------
        t0 = time.time()
        result["features"] = self.feature_extractor.generate_features(result)
        result["timing"]["Features"] = int((time.time() - t0) * 1000)
        
        result["timing"]["Total QI"] = sum(result["timing"].values())
        
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Query Intelligence Pipeline")
    parser.add_argument("--query", type=str, required=True, help="Test query")
    args = parser.parse_args()
    
    pipeline = QueryIntelligencePipeline()
    result = pipeline.analyze(args.query)
    
    print(json.dumps(result, indent=2))
