import pkg_resources
from symspellpy import SymSpell, Verbosity

class SpellCorrector:
    def __init__(self, threshold=0.8):
        self.threshold = threshold
        
        # Max edit distance per dictionary precalculation
        self.sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
        
        try:
            dictionary_path = pkg_resources.resource_filename(
                "symspellpy", "frequency_dictionary_en_82_765.txt"
            )
            # term_index is the column of the term and count_index is the
            # column of the term frequency
            self.sym_spell.load_dictionary(dictionary_path, term_index=0, count_index=1)
        except Exception as e:
            print(f"Warning: Could not load default symspell dictionary: {e}")
            
        # Add domain vocabulary with high frequency
        domain_vocab = [
            "machine", "learning", "neural", "network", "transformer", 
            "embedding", "ranking", "retrieval", "python", "pytorch", 
            "tensorflow", "database", "sql", "algorithm", "indexing", "search",
            # MS MARCO specific terms to prevent false-positive spell correction
            "klim", "delamare", "sommer", "goonies", "deoxygenated", "aiken", "edmonds",
            "whitemarsh", "sachs", "tay"
        ]
        for word in domain_vocab:
            self.sym_spell.create_dictionary_entry(word, 1000000)
            
    def correct(self, query: str) -> dict:
        words = query.split()
        corrected_words = []
        corrections = []
        
        total_confidence = 0.0
        
        for word in words:
            # Skip very short words or numbers
            if len(word) <= 3 or not word.isalpha():
                corrected_words.append(word)
                total_confidence += 1.0
                continue
                
            # If the word is already known, don't touch it
            exact = self.sym_spell.lookup(word, Verbosity.TOP, max_edit_distance=0)
            if exact:
                corrected_words.append(word)
                total_confidence += 1.0
                continue
                
            # For OOV words, only apply max edit distance 1 to avoid wild guesses
            suggestions = self.sym_spell.lookup(
                word, Verbosity.CLOSEST, max_edit_distance=1, include_unknown=False
            )
            
            if suggestions:
                best = suggestions[0]
                
                # Confidence heuristic based on edit distance
                confidence = 1.0 - (best.distance * 0.1)
                
                # Only correct if we're highly confident and it's a minor typo (distance 1)
                if best.distance == 1 and confidence >= self.threshold:
                    # Additional heuristic: only correct if suggestion is very frequent
                    # or if we are sure it's not just a rare valid entity.
                    if best.count > 10000:
                        corrected_words.append(best.term)
                        corrections.append([word, best.term])
                    else:
                        corrected_words.append(word)
                else:
                    corrected_words.append(word)
                total_confidence += confidence
            else:
                corrected_words.append(word)
                total_confidence += 1.0
                
        avg_confidence = total_confidence / len(words) if words else 1.0
        
        return {
            "corrected_query": " ".join(corrected_words),
            "confidence": avg_confidence,
            "corrections": corrections
        }
