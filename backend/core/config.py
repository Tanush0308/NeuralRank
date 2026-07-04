import yaml
from pathlib import Path
from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"

class Settings(BaseSettings):
    # Dataset
    dataset_name: str
    dataset_passages: int
    dataset_queries: int

    # Model
    embedding_model: str
    embedding_dimension: int
    embedding_device: str

    # Retrieval
    bm25_top_k: int
    vector_top_k: int
    rrf_k: int

def load_yaml(file_name: str) -> dict:
    file_path = CONFIG_DIR / file_name
    with open(file_path, "r") as f:
        return yaml.safe_load(f)

def get_settings() -> Settings:
    dataset_cfg = load_yaml("dataset.yaml")["dataset"]
    model_cfg = load_yaml("model.yaml")["embedding"]
    retrieval_cfg = load_yaml("retrieval.yaml")

    return Settings(
        dataset_name=dataset_cfg["name"],
        dataset_passages=dataset_cfg["passages"],
        dataset_queries=dataset_cfg["queries"],
        
        embedding_model=model_cfg["model"],
        embedding_dimension=model_cfg["dimension"],
        embedding_device=model_cfg["device"],

        bm25_top_k=retrieval_cfg["bm25"]["top_k"],
        vector_top_k=retrieval_cfg["vector"]["top_k"],
        rrf_k=retrieval_cfg["rrf"]["k"]
    )

settings = get_settings()
