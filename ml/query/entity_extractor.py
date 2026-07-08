class EntityExtractor:
    _nlp = None

    def __init__(self):
        if EntityExtractor._nlp is None:
            try:
                import spacy
                EntityExtractor._nlp = spacy.load("en_core_web_sm")
            except Exception as e:
                print(f"Warning: spaCy or en_core_web_sm not found, using fallback. {e}")
        self.nlp = EntityExtractor._nlp
            
        self.tech_dictionary = {
            "machine learning": "TECH",
            "deep learning": "TECH",
            "neural network": "TECH",
            "transformer": "TECH",
            "embedding": "TECH",
            "retrieval": "TECH",
            "bm25": "TECH",
            "python": "TECH",
            "pytorch": "TECH",
            "tensorflow": "TECH",
            "database": "TECH",
            "sql": "TECH",
            "elasticsearch": "TECH",
            "qdrant": "TECH"
        }

    def extract(self, query: str) -> dict:
        entities = []
        
        # 1. spaCy extraction
        if self.nlp:
            doc = self.nlp(query)
            for ent in doc.ents:
                if ent.label_ in ["PERSON", "ORG", "PRODUCT", "TOPIC", "GPE"]:
                    entities.append({
                        "text": ent.text,
                        "type": ent.label_
                    })
                    
        # 2. Custom dictionary extraction
        query_lower = query.lower()
        for tech_term, tech_type in self.tech_dictionary.items():
            if tech_term in query_lower:
                # Basic check to avoid duplicates if spaCy caught it
                if not any(e["text"].lower() == tech_term for e in entities):
                    entities.append({
                        "text": tech_term,
                        "type": tech_type
                    })
                    
        return {
            "entities": entities
        }
