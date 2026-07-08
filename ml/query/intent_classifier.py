class IntentClassifier:
    def __init__(self):
        # Basic rule-based patterns
        self.patterns = {
            "DEFINITION": [r"^what is", r"^define", r"^meaning of", r"what does .* mean"],
            "HOW_TO": [r"^how to", r"^how do", r"^guide to", r"^tutorial"],
            "COMPARISON": [r"vs", r"versus", r"compare", r"difference between", r"better"],
            "NAVIGATION": [r"login", r"signup", r"download", r"homepage", r"website"],
            "RECOMMENDATION": [r"best", r"top", r"recommendation", r"good"],
        }
        import re
        self.compiled_patterns = {
            intent: [re.compile(p, re.IGNORECASE) for p in patterns]
            for intent, patterns in self.patterns.items()
        }

    def classify(self, query: str) -> dict:
        for intent, patterns in self.compiled_patterns.items():
            for p in patterns:
                if p.search(query):
                    return {
                        "intent": intent,
                        "confidence": 0.95
                    }
                    
        # If it's a bit long and doesn't match above, it's informational
        if len(query.split()) >= 3:
            return {
                "intent": "INFORMATIONAL",
                "confidence": 0.6
            }
            
        return {
            "intent": "UNKNOWN",
            "confidence": 0.5
        }
