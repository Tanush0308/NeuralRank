import pickle
from pathlib import Path

class FeatureProcessor:
    def __init__(self):
        self.fitted = False

    def fit(self, X):
        # For LambdaMART, tree models do not require strict normalization.
        # This is a placeholder for future standardization/normalization needs.
        self.fitted = True

    def transform(self, X):
        if not self.fitted:
            raise ValueError("FeatureProcessor not fitted.")
        return X
        
    def save(self, filepath: str):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
            
    @classmethod
    def load(cls, filepath: str):
        with open(filepath, "rb") as f:
            return pickle.load(f)
