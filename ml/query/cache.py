import functools
import yaml
import os

class QueryCache:
    def __init__(self, config_path="configs/query_config.yaml"):
        self.enabled = False
        try:
            if os.path.exists(config_path):
                with open(config_path, "r") as f:
                    config = yaml.safe_load(f)
                    if config and "cache" in config and config["cache"].get("enabled", False):
                        self.enabled = True
        except Exception:
            pass

    def get_cached_func(self, func):
        if not self.enabled:
            return func
        return functools.lru_cache(maxsize=1024)(func)
