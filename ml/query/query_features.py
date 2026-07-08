class QueryFeatureExtractor:
    def __init__(self):
        self.intent_mapping = {
            "UNKNOWN": 0,
            "INFORMATIONAL": 1,
            "DEFINITION": 2,
            "HOW_TO": 3,
            "COMPARISON": 4,
            "NAVIGATION": 5,
            "RECOMMENDATION": 6
        }
        
    def generate_features(self, analysis_result: dict) -> list:
        # Generate new features, DO NOT overlap with existing 16 LTR features
        
        query = analysis_result.get("original_query", "")
        words = query.split()
        
        query_length = len(query)
        word_count = len(words)
        entity_count = len(analysis_result.get("entities", []))
        
        intent = analysis_result.get("intent", "UNKNOWN")
        intent_id = self.intent_mapping.get(intent, 0)
        
        difficulty_score = analysis_result.get("difficulty_score", 0.0)
        was_corrected = 1.0 if analysis_result.get("corrected", False) else 0.0
        expansion_count = len(analysis_result.get("expanded_queries", []))
        confidence_score = analysis_result.get("query_confidence", 1.0)
        
        features = [
            float(query_length),
            float(word_count),
            float(entity_count),
            float(intent_id),
            float(difficulty_score),
            float(was_corrected),
            float(expansion_count),
            float(confidence_score)
        ]
        
        return features
