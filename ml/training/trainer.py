import os
import torch
import math
from sentence_transformers import CrossEncoder
from sentence_transformers.cross_encoder.evaluation import CEBinaryClassificationEvaluator
from torch.utils.data import DataLoader
from backend.core.logger import logger

class NeuralRankTrainer:
    def __init__(self, config: dict):
        self.config = config
        self.model_name = config["model"]["base_model"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        logger.info(f"Initializing Trainer with {self.model_name} on {self.device}")
        
        # Initialize CrossEncoder
        self.model = CrossEncoder(
            self.model_name,
            num_labels=1, 
            max_length=512,
            device=self.device
        )

    def train(self, train_examples, val_examples):
        train_batch_size = self.config["training"]["batch_size"]
        
        train_dataloader = DataLoader(
            train_examples, 
            shuffle=True, 
            batch_size=train_batch_size
        )
        
        # Evaluator for validation
        evaluator = CEBinaryClassificationEvaluator.from_input_examples(val_examples, name='neuralrank-val')
        
        epochs = self.config["training"]["epochs"]
        warmup_steps = math.ceil(len(train_dataloader) * epochs * 0.1) # 10% warmup
        
        save_path = self.config["checkpoint"]["save_dir"]
        
        logger.info(f"Starting training for {epochs} epochs...")
        logger.info(f"Batch size: {train_batch_size}, LR: {self.config['training']['learning_rate']}")
        
        self.model.fit(
            train_dataloader=train_dataloader,
            evaluator=evaluator,
            epochs=epochs,
            evaluation_steps=self.config["training"]["evaluation_steps"],
            warmup_steps=warmup_steps,
            output_path=save_path,
            optimizer_class=torch.optim.AdamW,
            optimizer_params={'lr': float(self.config["training"]["learning_rate"])},
            use_amp=self.config["training"]["fp16"],
            show_progress_bar=True,
            save_best_model=True
        )
        logger.info(f"Training completed. Best model saved to {save_path}")
