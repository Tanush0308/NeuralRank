import os
import random
import numpy as np
import torch
import json
import yaml
from pathlib import Path
from backend.core.config import PROJECT_ROOT
from backend.core.logger import logger
from ml.training.dataset import RankingDataset
from ml.training.trainer import NeuralRankTrainer

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        
def load_config():
    with open("configs/training_config.yaml", "r") as f:
        return yaml.safe_load(f)

def main():
    config = load_config()
    set_seed(config["experiment"]["seed"])
    
    logger.info("Starting Custom NeuralRank Training Pipeline")
    logger.info("Checking training cache...")
    
    dataset_handler = RankingDataset()
    try:
        train_examples, val_examples = dataset_handler.load_dataset(config)
    except FileNotFoundError as e:
        logger.error(str(e))
        logger.error("Failed to load training examples.")
        return
        
    if not train_examples:
        logger.error("Failed to load training examples.")
        return
        
    trainer = NeuralRankTrainer(config)
    
    logger.info("Starting training...")
    trainer.train(train_examples, val_examples)
    
    # Save experiment logs (metadata)
    metrics_path = PROJECT_ROOT / "experiments" / "runs" / "experiment_001" / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump({
            "status": "completed",
            "train_samples": len(train_examples),
            "val_samples": len(val_examples),
            "learning_rate": config["training"]["learning_rate"],
            "batch_size": config["training"]["batch_size"],
            "seed": config["experiment"]["seed"]
        }, f)
        
    logger.info("Pipeline completed successfully.")

if __name__ == "__main__":
    main()
