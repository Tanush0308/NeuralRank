import time
import threading
from typing import Dict, List
import numpy as np

class MetricsManager:
    _instance = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return
        
        self.lock = threading.Lock()
        self.total_queries = 0
        self.cache_hits = 0
        
        self.latencies: List[float] = []
        self.gpu_inference_times: List[float] = []
        self.retrieval_times: List[float] = []
        
        # Analytics Metrics
        self.queue_length = 0
        self.dropped_events = 0
        self.successful_inserts = 0
        self.failed_inserts = 0
        self.retry_count = 0
        
        self.batch_sizes: List[int] = []
        self.insert_times: List[float] = []
        
        self._initialized = True

    def record_query(self, latency_ms: float, cache_hit: bool, gpu_ms: float = 0.0, retrieval_ms: float = 0.0):
        with self.lock:
            self.total_queries += 1
            if cache_hit:
                self.cache_hits += 1
            
            # Keep last 1000 requests for latency percentiles to avoid memory leak
            if len(self.latencies) > 1000:
                self.latencies = self.latencies[-1000:]
                self.gpu_inference_times = self.gpu_inference_times[-1000:]
                self.retrieval_times = self.retrieval_times[-1000:]
                
            self.latencies.append(latency_ms)
            if not cache_hit:
                self.gpu_inference_times.append(gpu_ms)
                self.retrieval_times.append(retrieval_ms)

    def record_queue_length(self, length: int):
        with self.lock:
            self.queue_length = length
            
    def record_dropped_event(self):
        with self.lock:
            self.dropped_events += 1
            
    def record_failed_insert(self):
        with self.lock:
            self.failed_inserts += 1
            
    def record_retry(self):
        with self.lock:
            self.retry_count += 1

    def record_batch_write(self, batch_size: int, latency_ms: float):
        with self.lock:
            self.successful_inserts += batch_size
            if len(self.batch_sizes) > 1000:
                self.batch_sizes = self.batch_sizes[-1000:]
                self.insert_times = self.insert_times[-1000:]
            self.batch_sizes.append(batch_size)
            self.insert_times.append(latency_ms)

    def get_metrics(self) -> Dict[str, float]:
        with self.lock:
            cache_hit_rate = (self.cache_hits / self.total_queries) if self.total_queries > 0 else 0.0
            
            metrics = {
                "total_queries": self.total_queries,
                "cache_hit_rate": cache_hit_rate,
            }
            
            if self.latencies:
                metrics.update({
                    "average_latency": float(np.mean(self.latencies)),
                    "p50_latency": float(np.percentile(self.latencies, 50)),
                    "p95_latency": float(np.percentile(self.latencies, 95)),
                    "p99_latency": float(np.percentile(self.latencies, 99)),
                })
            else:
                metrics.update({
                    "average_latency": 0.0,
                    "p50_latency": 0.0,
                    "p95_latency": 0.0,
                    "p99_latency": 0.0,
                })
                
            if self.gpu_inference_times:
                metrics["average_gpu_inference_time"] = float(np.mean(self.gpu_inference_times))
            else:
                metrics["average_gpu_inference_time"] = 0.0
                
            if self.retrieval_times:
                metrics["average_retrieval_time"] = float(np.mean(self.retrieval_times))
            else:
                metrics["average_retrieval_time"] = 0.0
                
            metrics.update({
                "analytics_queue_length": self.queue_length,
                "analytics_dropped_events": self.dropped_events,
                "analytics_successful_inserts": self.successful_inserts,
                "analytics_failed_inserts": self.failed_inserts,
                "analytics_retry_count": self.retry_count,
            })
            
            if self.batch_sizes:
                metrics["analytics_avg_batch_size"] = float(np.mean(self.batch_sizes))
                metrics["analytics_avg_insert_time_ms"] = float(np.mean(self.insert_times))
            else:
                metrics["analytics_avg_batch_size"] = 0.0
                metrics["analytics_avg_insert_time_ms"] = 0.0
                
            return metrics
            
    def export_prometheus(self) -> str:
        metrics = self.get_metrics()
        prom_str = ""
        for k, v in metrics.items():
            prom_str += f"search_{k} {v}\n"
        return prom_str

metrics_manager = MetricsManager()
