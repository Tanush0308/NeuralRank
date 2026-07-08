class QueryDifficultyPredictor:
    def __init__(self):
        self.question_words = {"how", "why", "what", "where", "who", "when"}

    def predict(self, query: str, entity_count: int = 0) -> dict:
        words = query.split()
        length = len(words)
        
        # Calculate a basic difficulty score
        score = 0.0
        
        # Longer queries tend to be harder
        if length > 5:
            score += 0.4
        elif length > 3:
            score += 0.2
            
        # Questions are often harder
        if any(w.lower() in self.question_words for w in words):
            score += 0.3
            
        # Entities make it more specific/harder
        score += min(0.3, entity_count * 0.15)
        
        # Cap score
        score = min(1.0, score)
        
        if score > 0.6:
            difficulty = "HARD"
        elif score > 0.3:
            difficulty = "MEDIUM"
        else:
            difficulty = "EASY"
            
        return {
            "difficulty": difficulty,
            "score": round(score, 2)
        }
