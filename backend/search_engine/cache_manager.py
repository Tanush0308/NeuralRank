import hashlib
import json
import yaml
from collections import OrderedDict
from typing import Optional, Dict, Any
from backend.core.config import PROJECT_ROOT
from backend.core.logger import logger

class SearchCache:
    _instance = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return
            
        self.enabled = False
        self.redis_client = None
        self.lru_cache = OrderedDict()
        self.lru_capacity = 1000
        
        try:
            with open(PROJECT_ROOT / "configs/production_config.yaml", "r") as f:
                self.config = yaml.safe_load(f)
                cache_cfg = self.config.get("cache", {})
                self.enabled = cache_cfg.get("enabled", False)
                if self.enabled and cache_cfg.get("backend") == "redis":
                    try:
                        import redis
                        redis_url = cache_cfg.get("redis_url", "redis://localhost:6379/0")
                        self.redis_client = redis.from_url(redis_url)
                        # Test connection
                        self.redis_client.ping()
                        logger.info("SearchCache initialized with Redis backend.")
                    except Exception as e:
                        logger.warning(f"Redis initialization failed: {e}. Falling back to in-memory LRU cache.")
                        self.redis_client = None
                else:
                    if self.enabled:
                        logger.info("SearchCache initialized with LRU backend.")
        except Exception as e:
            logger.warning(f"Failed to load cache configuration: {e}")
            
        self._initialized = True

    def _generate_key(self, query: str, config_hash: str) -> str:
        # Key contains query + neuralrank version + lambdamart version etc.
        raw_key = f"{query}_{config_hash}"
        return hashlib.md5(raw_key.encode('utf-8')).hexdigest()

    def get(self, query: str, config_hash: str) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
            
        key = self._generate_key(query, config_hash)
        
        if self.redis_client:
            try:
                data = self.redis_client.get(key)
                if data:
                    return json.loads(data)
            except Exception as e:
                logger.error(f"Redis get error: {e}")
                
        else:
            if key in self.lru_cache:
                self.lru_cache.move_to_end(key)
                return self.lru_cache[key]
                
        return None

    def set(self, query: str, config_hash: str, results: Dict[str, Any], ttl_seconds: int = 3600):
        if not self.enabled:
            return
            
        key = self._generate_key(query, config_hash)
        
        if self.redis_client:
            try:
                self.redis_client.setex(key, ttl_seconds, json.dumps(results))
            except Exception as e:
                logger.error(f"Redis set error: {e}")
        else:
            self.lru_cache[key] = results
            self.lru_cache.move_to_end(key)
            if len(self.lru_cache) > self.lru_capacity:
                self.lru_cache.popitem(last=False)

    def invalidate(self):
        if not self.enabled:
            return
        if self.redis_client:
            try:
                self.redis_client.flushdb()
            except Exception as e:
                logger.error(f"Redis invalidate error: {e}")
        self.lru_cache.clear()
