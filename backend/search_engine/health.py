import torch

class HealthChecker:
    @staticmethod
    def check_health(models_loaded: bool) -> dict:
        gpu_available = torch.cuda.is_available()
        gpu_count = torch.cuda.device_count() if gpu_available else 0
        
        status = "healthy" if models_loaded else "warming_up"
        
        return {
            "status": status,
            "models_loaded": models_loaded,
            "gpu_available": gpu_available,
            "gpu_count": gpu_count
        }
