import os
import json
import yaml
import time
from datetime import datetime
from pathlib import Path
import torch

from backend.core.config import PROJECT_ROOT

class ExperimentTracker:
    def __init__(self, model_version: str):
        self.model_version = model_version
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_name = f"{model_version}-{timestamp}"
        self.run_dir = PROJECT_ROOT / "experiments" / "runs" / self.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
    def _save_json(self, data: dict, filename: str):
        with open(self.run_dir / filename, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
            
    def _save_yaml(self, data: dict, filename: str):
        with open(self.run_dir / filename, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False)

    def log_metrics(self, metrics: dict):
        self._save_json(metrics, "metrics.json")
        
    def log_training_summary(self, summary: dict):
        self._save_json(summary, "training_summary.json")
        
    def log_evaluation_report(self, report: dict):
        self._save_json(report, "evaluation_report.json")
        
    def log_config(self, config: dict):
        self._save_yaml(config, "config.yaml")
        
    def snapshot_ranking_config(self):
        ranking_config_path = PROJECT_ROOT / "backend" / "config" / "ranking_config.yaml"
        if ranking_config_path.exists():
            with open(ranking_config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            self._save_yaml(data, "ranking_config_snapshot.yaml")
            
    def generate_hardware_info(self):
        info = {
            "cuda_available": torch.cuda.is_available(),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
        }
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda
            vram_bytes = torch.cuda.get_device_properties(0).total_memory
            info["vram"] = f"{vram_bytes / (1024**3):.1f}GB"
        
        self._save_json(info, "hardware.json")

if __name__ == "__main__":
    print("Testing Experiment Tracker...")
    tracker = ExperimentTracker("neuralrank-v1-final")
    
    # Mock data for testing
    metrics = {
        "model_version": "neuralrank-v1-final",
        "base_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "dataset": "MS MARCO",
        "training_samples": 50000,
        "epochs": 3,
        "negative_strategy": "advanced-hard-negative-v2",
        "metrics": {
            "base_mrr@10": 0.855,
            "neuralrank_mrr@10": 0.868,
            "base_ndcg@10": 0.886,
            "neuralrank_ndcg@10": 0.893
        }
    }
    
    config = {
        "learning_rate": 2e-5,
        "batch_size": 16
    }
    
    tracker.log_metrics(metrics)
    tracker.log_config(config)
    tracker.snapshot_ranking_config()
    tracker.generate_hardware_info()
    tracker.log_training_summary({"status": "completed"})
    tracker.log_evaluation_report({"status": "completed"})
    
    print(f"Experiment saved to {tracker.run_dir}")
