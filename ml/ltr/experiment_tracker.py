import logging

logger = logging.getLogger(__name__)

class ExperimentTracker:
    def __init__(self, enabled=False):
        self.enabled = enabled
        
    def log_parameters(self, params: dict):
        if not self.enabled:
            return
        logger.info(f"MLflow parameters: {params}")
        
    def log_metrics(self, metrics: dict, step=None):
        if not self.enabled:
            return
        logger.info(f"MLflow metrics: {metrics} at step {step}")
        
    def log_model(self, model_path: str):
        if not self.enabled:
            return
        logger.info(f"MLflow model logged from: {model_path}")
