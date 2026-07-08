import asyncio
import time
import numpy as np

from backend.search_engine.orchestrator import SearchOrchestrator
from backend.search_engine.model_manager import ModelManager

async def run_user_queries(orchestrator, num_requests, queries):
    latencies = []
    
    start_time = time.time()
    
    tasks = []
    for i in range(num_requests):
        q = queries[i % len(queries)]
        tasks.append(orchestrator.async_search(q))
        
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    total_time = time.time() - start_time
    
    for r in results:
        if isinstance(r, dict) and "latency_ms" in r:
            latencies.append(r["latency_ms"])
            
    qps = num_requests / total_time
    
    if latencies:
        return {
            "qps": qps,
            "p50": np.percentile(latencies, 50),
            "p95": np.percentile(latencies, 95),
            "p99": np.percentile(latencies, 99)
        }
    return None

async def main():
    print("Initializing components for Load Test...")
    manager = ModelManager()
    manager.warmup_models()
    orchestrator = SearchOrchestrator()
    
    # Pre-cache test queries
    queries = [
        "machine learning tutorial",
        "deep learning course",
        "python programming for beginners",
        "how to learn react fast",
        "what is neural ranking"
    ]
    
    print("Warming up orchestrator...")
    await orchestrator.async_search("warmup")
    
    user_loads = [10, 50, 100]
    
    print("\n================================")
    print("LOAD TEST RESULTS (Internal)")
    print("================================")
    
    for num_users in user_loads:
        print(f"\nSimulating {num_users} concurrent requests...")
        metrics = await run_user_queries(orchestrator, num_users, queries)
        
        if metrics:
            print(f"Queries/sec: {metrics['qps']:.2f}")
            print(f"p50 Latency: {metrics['p50']:.0f} ms")
            print(f"p95 Latency: {metrics['p95']:.0f} ms")
            print(f"p99 Latency: {metrics['p99']:.0f} ms")
        else:
            print("Test failed. No metrics gathered.")

if __name__ == "__main__":
    asyncio.run(main())
