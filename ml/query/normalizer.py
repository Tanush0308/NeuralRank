import json
import re

class QueryNormalizer:
    def __init__(self):
        # Terms that should be preserved in their exact case or at least recognized
        self.preserved_terms = {
            "c++": "c++",
            "c#": "c#",
            ".net": ".net",
            "python3": "python3"
        }

    def normalize(self, query: str) -> dict:
        original = query
        
        # Lowercase
        normalized = query.lower()
        
        # Unicode normalization - not strictly needed if we just do basic ascii filtering, 
        # but let's do a basic clean.
        normalized = normalized.encode('ascii', 'ignore').decode('utf-8')
        
        # Punctuation handling
        # We want to remove most punctuation, but preserve . and + and # for .net, c++, c#
        # Let's just remove anything that is not alphanumeric, space, ., +, #
        normalized = re.sub(r'[^a-z0-9\s\.\+\#]', '', normalized)
        
        # Space cleanup
        normalized = re.sub(r'\s+', ' ', normalized).strip()
        
        return {
            "original_query": original,
            "normalized_query": normalized,
            "changed": original != normalized
        }
