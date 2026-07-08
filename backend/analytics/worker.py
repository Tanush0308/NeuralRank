import asyncio
import time
from typing import List, Dict, Any
from backend.core.logger import logger
from backend.analytics.repository import AnalyticsRepository
from backend.search_engine.metrics import metrics_manager

class AnalyticsWorker:
    def __init__(self, repository: AnalyticsRepository, config: Dict[str, Any]):
        self.repository = repository
        self.config = config
        
        self.max_queue_size = self.config.get("queue_size", 10000)
        self.batch_size = self.config.get("batch_size", 100)
        self.flush_interval = self.config.get("flush_interval", 2.0)
        
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=self.max_queue_size)
        
        self._task = None
        self._running = False
        self._batch: List[Dict[str, Any]] = []
        self._last_flush_time = time.time()
        
        self._processed_events = 0
        self._failed_events = 0

    @property
    def is_running(self):
        return self._running

    @property
    def pending_events(self):
        return self.queue.qsize() + len(self._batch)

    @property
    def processed_events(self):
        return self._processed_events

    @property
    def failed_events(self):
        return self._failed_events

    def start(self):
        if not self._running:
            self._running = True
            self._task = asyncio.create_task(self._process_loop())
            logger.info("Analytics background worker started.")

    async def stop(self):
        if self._running:
            self._running = False
            
            # Drain queue into batch
            while not self.queue.empty():
                try:
                    event = self.queue.get_nowait()
                    self._batch.append(event)
                except asyncio.QueueEmpty:
                    break
                    
            if self._batch:
                await self._flush()
                
            if self._task:
                self._task.cancel()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass
            logger.info("Analytics background worker stopped safely.")

    def enqueue(self, event: Dict[str, Any]):
        """
        Non-blocking enqueue. If queue is full, drops the event to save latency.
        """
        try:
            self.queue.put_nowait(event)
            # Update metrics
            if hasattr(metrics_manager, "record_queue_length"):
                metrics_manager.record_queue_length(self.queue.qsize())
        except asyncio.QueueFull:
            logger.warning("Analytics queue full! Dropping event to preserve latency.")
            if hasattr(metrics_manager, "record_dropped_event"):
                metrics_manager.record_dropped_event()

    async def _process_loop(self):
        while self._running:
            try:
                # Wait for an item or timeout after the flush interval
                time_since_last_flush = time.time() - self._last_flush_time
                timeout = max(0.1, self.flush_interval - time_since_last_flush)
                
                try:
                    event = await asyncio.wait_for(self.queue.get(), timeout=timeout)
                    self._batch.append(event)
                    self.queue.task_done()
                except asyncio.TimeoutError:
                    # Timeout reached, just flush what we have
                    pass
                
                # Check if we should flush
                if len(self._batch) >= self.batch_size or (time.time() - self._last_flush_time) >= self.flush_interval:
                    if self._batch:
                        await self._flush()
                        
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in analytics worker loop: {e}")
                await asyncio.sleep(1.0) # avoid tight loop on failure

    async def _flush(self):
        if not self._batch:
            return
            
        start_time = time.time()
        batch_to_insert = self._batch[:]
        self._batch = []
        self._last_flush_time = time.time()
        
        success = False
        retries = self.config.get("retry_count", 3)
        delay = self.config.get("retry_delay", 1.0)
        
        for attempt in range(retries):
            # We assume repository implements insert_batch which handles everything in one transaction
            if hasattr(self.repository, "insert_batch"):
                success = await self.repository.insert_batch(batch_to_insert)
            else:
                # Fallback if no insert_batch
                success = True
                for event in batch_to_insert:
                    event_type = event.get("type")
                    if event_type == "search":
                        s = await self.repository.insert_search_event(event["data"]["search_log"], event["data"]["results"])
                        success = success and s
                    # ... other fallbacks omitted for brevity since we implemented insert_batch
                    
            if success:
                latency = (time.time() - start_time) * 1000
                logger.info(f"Batch Written: {len(batch_to_insert)} events in {latency:.2f}ms")
                self._processed_events += len(batch_to_insert)
                if hasattr(metrics_manager, "record_batch_write"):
                    metrics_manager.record_batch_write(len(batch_to_insert), latency)
                break
                
            logger.warning(f"Batch Failed (Attempt {attempt+1}/{retries}). Retrying in {delay}s...")
            await asyncio.sleep(delay)
            
        if not success:
            logger.error(f"Batch completely failed after {retries} retries. Dropping {len(batch_to_insert)} events.")
            self._failed_events += len(batch_to_insert)
            if hasattr(metrics_manager, "record_dropped_event"):
                for _ in batch_to_insert:
                    metrics_manager.record_dropped_event()
