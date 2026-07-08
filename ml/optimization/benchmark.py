"""
NeuralRank Production Benchmark — Phase 3.3 Final
==================================================
Official production benchmark measuring:
- Cold Start vs Warm Start latency
- P50 / P95 / P99 latencies
- Throughput (QPS)
- MRR@10, NDCG@10
- Per-stage latency breakdown (QI, Retrieval, Neural, LTR)
- Memory, CPU, GPU utilization
- Singleton load count validation
- Redis cache hit rate
"""

import json
import time
import os
import sys
import psutil
import asyncio
import statistics
from pathlib import Path

from backend.core.config import PROJECT_ROOT
from backend.core.logger import logger
from ml.evaluation.metrics import mrr_at_k, ndcg_at_k
from ml.evaluation.compare_rankers import load_qrels, load_queries

from ml.ltr.inference import LTRSearchRanker
from backend.search_engine.orchestrator import SearchOrchestrator
from backend.search_engine.model_manager import ModelManager


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def get_memory_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def get_cpu_percent():
    return psutil.Process(os.getpid()).cpu_percent(interval=0.1)


def get_gpu_utilization():
    try:
        import torch
        if torch.cuda.is_available():
            # Memory-based utilization proxy
            allocated = torch.cuda.memory_allocated() / (1024 ** 2)
            reserved = torch.cuda.memory_reserved() / (1024 ** 2)
            total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
            return {
                "device": torch.cuda.get_device_name(0),
                "allocated_mb": round(allocated, 1),
                "reserved_mb": round(reserved, 1),
                "total_mb": round(total, 1),
                "utilization_pct": round(allocated / total * 100, 1)
            }
    except Exception:
        pass
    return {"device": "CPU only", "allocated_mb": 0, "reserved_mb": 0, "total_mb": 0, "utilization_pct": 0}


def percentile(data, p):
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = max(0, int(len(sorted_data) * p / 100) - 1)
    return sorted_data[idx]


# ---------------------------------------------------------------------------
# Legacy pipeline
# ---------------------------------------------------------------------------

def evaluate_legacy(queries, qrels):
    print("\nEvaluating Legacy LTR Pipeline...")
    pipeline = LTRSearchRanker()
    pipeline.search("warmup")

    all_results = []
    latencies = []
    cold_latency = None

    start_time_total = time.time()
    for i, (query_id, query_text) in enumerate(queries):
        start = time.time()
        results = pipeline.search(query=query_text)
        latency = (time.time() - start) * 1000

        if i == 0:
            cold_latency = latency
        else:
            latencies.append(latency)

        retrieved_docs = [str(doc["doc_id"]) for doc in results]
        all_results.append((query_id, retrieved_docs))

    total_time = time.time() - start_time_total

    return {
        "MRR@10": mrr_at_k(all_results, qrels, k=10),
        "NDCG@10": ndcg_at_k(all_results, qrels, k=10),
        "Cold Latency ms": round(cold_latency or 0, 1),
        "Warm Avg ms": round(statistics.mean(latencies) if latencies else 0, 1),
        "Warm Median ms": round(statistics.median(latencies) if latencies else 0, 1),
        "P95 ms": round(percentile(latencies, 95), 1),
        "P99 ms": round(percentile(latencies, 99), 1),
        "Throughput QPS": round(len(queries) / total_time, 2),
    }


# ---------------------------------------------------------------------------
# Production pipeline
# ---------------------------------------------------------------------------

async def evaluate_production(queries, qrels, enable_qi=True):
    label = "QI ON" if enable_qi else "QI OFF"
    print(f"\nEvaluating Production Pipeline ({label})...")

    # CRITICAL: Flush cache before each evaluation run.
    # Redis persists between runs — stale cached results will give 1ms fake latency
    # and return quality scores from previous (possibly degraded) pipeline versions.
    from backend.search_engine.cache_manager import SearchCache
    cache = SearchCache()
    if cache.redis_client:
        try:
            cache.redis_client.flushdb()
            print(f"  [Benchmark] Redis cache flushed for clean measurement.")
        except Exception as e:
            print(f"  [Benchmark] Cache flush failed (non-fatal): {e}")
    else:
        cache.lru_cache.clear()
        print(f"  [Benchmark] LRU cache cleared for clean measurement.")

    manager = ModelManager()
    manager.warmup_models()

    orchestrator = SearchOrchestrator(enable_query_intelligence=enable_qi)

    # Warmup run — not counted in metrics
    await orchestrator.async_search("warmup query for system warmup")

    all_results = []
    latencies = []
    cold_latency = None
    cache_hits = 0
    stage_times = {"query_processing": [], "retrieval": [], "neural": [], "ltr": []}

    start_time_total = time.time()
    for i, (query_id, query_text) in enumerate(queries):
        start = time.time()
        result_payload = await orchestrator.async_search(query_text)
        latency = (time.time() - start) * 1000

        results = result_payload["results"]
        trace = result_payload.get("trace", {})

        if result_payload.get("cache_hit"):
            cache_hits += 1

        if i == 0:
            cold_latency = latency
        else:
            latencies.append(latency)
            for stage in stage_times:
                if stage in trace:
                    stage_times[stage].append(trace[stage])

        retrieved_docs = [str(doc["doc_id"]) for doc in results]
        all_results.append((query_id, retrieved_docs))

    total_time = time.time() - start_time_total
    n_warm = len(latencies)
    cache_hit_rate = (cache_hits / len(queries) * 100) if queries else 0

    return {
        "MRR@10": mrr_at_k(all_results, qrels, k=10),
        "NDCG@10": ndcg_at_k(all_results, qrels, k=10),
        "Cold Latency ms": round(cold_latency or 0, 1),
        "Warm Avg ms": round(statistics.mean(latencies) if latencies else 0, 1),
        "Warm Median ms": round(statistics.median(latencies) if latencies else 0, 1),
        "P95 ms": round(percentile(latencies, 95), 1),
        "P99 ms": round(percentile(latencies, 99), 1),
        "Throughput QPS": round(len(queries) / total_time, 2),
        "Cache Hit Rate %": round(cache_hit_rate, 1),
        "Stage Avg ms": {
            stage: round(statistics.mean(vals), 1) if vals else 0.0
            for stage, vals in stage_times.items()
        }
    }


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def print_results(label, m):
    print(f"\n{'=' * 42}")
    print(label)
    print(f"{'=' * 42}")
    print(f"  MRR@10:          {m['MRR@10']:.4f}")
    print(f"  NDCG@10:         {m['NDCG@10']:.4f}")
    print(f"  Cold Latency:    {m['Cold Latency ms']:.0f} ms")
    print(f"  Warm Avg:        {m['Warm Avg ms']:.0f} ms")
    print(f"  Warm Median:     {m['Warm Median ms']:.0f} ms")
    print(f"  P95:             {m['P95 ms']:.0f} ms")
    print(f"  P99:             {m['P99 ms']:.0f} ms")
    print(f"  Throughput:      {m['Throughput QPS']:.2f} QPS")
    if "Cache Hit Rate %" in m:
        print(f"  Cache Hit Rate:  {m['Cache Hit Rate %']:.1f}%")
    if "Stage Avg ms" in m:
        print(f"  -- Stage Breakdown (warm avg) --")
        for stage, ms in m["Stage Avg ms"].items():
            target = {"query_processing": 20, "retrieval": 80, "neural": 200, "ltr": 50}.get(stage)
            status = ""
            if target is not None:
                status = " [OK]" if ms <= target else f" [OVER TARGET: >{target}ms]"
            print(f"    {stage:<22} {ms:>6.0f} ms{status}")


def print_singleton_validation():
    manager = ModelManager()
    counts = manager.get_load_counts()
    print(f"\n{'=' * 42}")
    print("SINGLETON VALIDATION")
    print(f"{'=' * 42}")
    all_ok = True
    for component, count in counts.items():
        status = "[OK]" if count <= 1 else "[FAIL - LOADED MULTIPLE TIMES]"
        if count > 1:
            all_ok = False
        print(f"  {component:<25} loaded {count}x  {status}")
    if all_ok:
        print("  All singletons loaded exactly once. PASS")
    else:
        print("  WARNING: Some components loaded multiple times!")


def print_gpu_info(gpu):
    print(f"\n{'=' * 42}")
    print("GPU / MEMORY")
    print(f"{'=' * 42}")
    print(f"  Device:        {gpu['device']}")
    if gpu["total_mb"] > 0:
        print(f"  GPU Allocated: {gpu['allocated_mb']:.0f} MB / {gpu['total_mb']:.0f} MB ({gpu['utilization_pct']:.1f}%)")
        print(f"  GPU Reserved:  {gpu['reserved_mb']:.0f} MB")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("NeuralRank Production Benchmark (Phase 3.3 Final)")
    print("=" * 60)

    print("\nLoading evaluation data...")
    qrels = load_qrels()
    queries = load_queries()

    sample_size = min(50, len(queries))
    sample_queries = queries[:sample_size]
    print(f"Benchmarking on {sample_size} queries.\n")

    mem_start = get_memory_mb()

    # --- Legacy ---
    legacy_metrics = evaluate_legacy(sample_queries, qrels)
    mem_legacy = get_memory_mb()

    # --- Production QI OFF ---
    prod_no_qi = asyncio.run(evaluate_production(sample_queries, qrels, enable_qi=False))

    # --- Production QI ON ---
    prod_qi = asyncio.run(evaluate_production(sample_queries, qrels, enable_qi=True))

    mem_end = get_memory_mb()
    gpu_info = get_gpu_utilization()

    # --- Print Results ---
    print_results("BEFORE Phase 3.3 (Legacy LTR)", legacy_metrics)
    print_results("AFTER Phase 3.3 (Production, QI OFF)", prod_no_qi)
    print_results("AFTER Phase 3.3 (Production, QI ON)", prod_qi)

    # --- Memory ---
    print(f"\n{'=' * 42}")
    print("MEMORY USAGE")
    print(f"{'=' * 42}")
    print(f"  Start:    {mem_start:.0f} MB")
    print(f"  Legacy:   {mem_legacy:.0f} MB")
    print(f"  Final:    {mem_end:.0f} MB")

    print_gpu_info(gpu_info)
    print_singleton_validation()

    # --- Comparison Table ---
    print(f"\n{'=' * 60}")
    print("BEFORE vs AFTER COMPARISON")
    print(f"{'=' * 60}")
    print(f"{'Metric':<30} {'Legacy':>10} {'Prod QI OFF':>12} {'Prod QI ON':>12}")
    print("-" * 66)
    for k in ["MRR@10", "NDCG@10", "Warm Avg ms", "P95 ms", "Throughput QPS"]:
        lv = legacy_metrics.get(k, "-")
        nq = prod_no_qi.get(k, "-")
        qv = prod_qi.get(k, "-")
        print(f"  {k:<28} {str(lv):>10} {str(nq):>12} {str(qv):>12}")

    # --- Targets ---
    print(f"\n{'=' * 42}")
    print("PERFORMANCE TARGETS")
    print(f"{'=' * 42}")
    targets = {
        "Warm Avg ms": (prod_qi["Warm Avg ms"], 200, "<="),
        "MRR@10": (prod_qi["MRR@10"], 0.913, ">="),
        "NDCG@10": (prod_qi["NDCG@10"], 0.937, ">="),
        "Throughput QPS": (prod_qi["Throughput QPS"], 5.0, ">="),
    }
    for name, (val, target, op) in targets.items():
        if op == "<=":
            ok = val <= target
        else:
            ok = val >= target
        status = "PASS" if ok else "FAIL"
        print(f"  {name:<25} {val:>8}   target {op}{target}   [{status}]")

    # --- Save Report ---
    report = {
        "legacy": legacy_metrics,
        "production_no_qi": prod_no_qi,
        "production_qi": prod_qi,
        "memory_mb": {"start": mem_start, "legacy": mem_legacy, "final": mem_end},
        "gpu": gpu_info,
    }

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    out_path = reports_dir / "production_benchmark.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=4)

    print(f"\nReport saved to {out_path}")


if __name__ == "__main__":
    main()
