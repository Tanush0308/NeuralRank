import asyncio
import yaml
import time
from backend.core.config import PROJECT_ROOT
from backend.core.logger import logger

class BatchProcessor:
    def __init__(self, processor_func, max_size: int = 32, timeout_ms: int = 20):
        self.processor_func = processor_func
        self.max_size = max_size
        self.timeout_ms = timeout_ms / 1000.0
        
        # Override with config if available
        try:
            with open(PROJECT_ROOT / "configs/production_config.yaml", "r") as f:
                prod_cfg = yaml.safe_load(f)
                if prod_cfg and "batch" in prod_cfg and prod_cfg["batch"].get("enabled", False):
                    self.max_size = prod_cfg["batch"].get("max_size", max_size)
                    self.timeout_ms = prod_cfg["batch"].get("timeout_ms", timeout_ms) / 1000.0
        except Exception:
            pass

        self.queue = []
        self._lock = asyncio.Lock()
        self._task = None

    async def process(self, item):
        future = asyncio.get_event_loop().create_future()
        
        async with self._lock:
            self.queue.append((item, future))
            if len(self.queue) >= self.max_size:
                # Trigger immediately if full
                if self._task and not self._task.done():
                    self._task.cancel()
                self._task = asyncio.create_task(self._process_batch())
            elif self._task is None or self._task.done():
                # Start timeout task if this is the first item
                self._task = asyncio.create_task(self._wait_and_process())
                
        return await future

    async def _wait_and_process(self):
        try:
            await asyncio.sleep(self.timeout_ms)
        except asyncio.CancelledError:
            pass
        finally:
            await self._process_batch()

    async def _process_batch(self):
        async with self._lock:
            if not self.queue:
                return
            
            # Extract up to max_size items
            batch_to_process = self.queue[:self.max_size]
            self.queue = self.queue[self.max_size:]
            
        items = [item[0] for item in batch_to_process]
        futures = [item[1] for item in batch_to_process]
        
        try:
            # processor_func must handle a list of items and return a list of results
            results = await asyncio.to_thread(self.processor_func, items)
            
            # Dispatch results back to futures
            for future, result in zip(futures, results):
                if not future.done():
                    future.set_result(result)
        except Exception as e:
            logger.error(f"Batch processing failed: {e}")
            for future in futures:
                if not future.done():
                    future.set_exception(e)
