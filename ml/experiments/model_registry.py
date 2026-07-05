import json
import time
from pathlib import Path
from backend.core.config import PROJECT_ROOT

class ModelRegistry:
    def __init__(self, registry_file: str = "models/model_registry.json"):
        self.registry_path = PROJECT_ROOT / registry_file
        self._ensure_registry_exists()

    def _ensure_registry_exists(self):
        if not self.registry_path.exists():
            self.registry_path.parent.mkdir(parents=True, exist_ok=True)
            initial_data = {
                "production_model": None,
                "models": {}
            }
            self._save_registry(initial_data)

    def _load_registry(self) -> dict:
        with open(self.registry_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_registry(self, data: dict):
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    def register_model(self, model_name: str, path: str, base_model: str, dataset: str,
                       negative_strategy: str, metrics: dict, status: str = "development"):
        registry = self._load_registry()
        
        registry["models"][model_name] = {
            "path": path,
            "base_model": base_model,
            "dataset": dataset,
            "negative_strategy": negative_strategy,
            "metrics": metrics,
            "created_at": time.time(),
            "status": status
        }
        
        self._save_registry(registry)
        print(f"Registered model: {model_name} (Status: {status})")

    def list_models(self) -> dict:
        registry = self._load_registry()
        return registry["models"]

    def get_production_model(self) -> dict:
        registry = self._load_registry()
        prod_name = registry.get("production_model")
        if not prod_name:
            return None
        return registry["models"].get(prod_name)

    def promote_model(self, model_name: str):
        registry = self._load_registry()
        if model_name not in registry["models"]:
            raise ValueError(f"Model {model_name} not found in registry.")
            
        # Demote previous production model
        prod_name = registry.get("production_model")
        if prod_name and prod_name in registry["models"]:
            registry["models"][prod_name]["status"] = "archived"
            
        # Promote new model
        registry["models"][model_name]["status"] = "production"
        registry["production_model"] = model_name
        
        self._save_registry(registry)
        print(f"Promoted model {model_name} to production.")


if __name__ == "__main__":
    print("Testing Model Registry...")
    registry = ModelRegistry()
    
    # Simulate a new model registration
    metrics = {
        "MRR@10": 0.875,
        "NDCG@10": 0.900
    }
    
    registry.register_model(
        model_name="neuralrank-v2-test",
        path="models/checkpoints/neuralrank-v2-test",
        base_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        dataset="MS MARCO",
        negative_strategy="advanced-hard-negative-v3",
        metrics=metrics,
        status="development"
    )
    
    models = registry.list_models()
    print("\nCurrent Models in Registry:")
    for name, info in models.items():
        print(f"- {name}: {info['status']}")
        
    print("\nCurrent Production Model:")
    prod = registry.get_production_model()
    print(prod)
