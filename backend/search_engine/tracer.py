import time
from typing import Dict

class SearchTracer:
    """
    Tracks per-stage latency across the search pipeline.
    
    `finish()` freezes the total_ms at call time — calling it multiple times
    returns the same snapshot. This is important for analytics isolation:
    the latency timer must stop before any async I/O begins.
    """
    def __init__(self):
        self.traces = {}
        self.start_times = {}
        self.total_start = time.time()
        self._frozen = False
        self._frozen_total_ms = None

    def start(self, phase: str):
        self.start_times[phase] = time.time()

    def end(self, phase: str):
        if phase in self.start_times:
            elapsed_ms = int((time.time() - self.start_times[phase]) * 1000)
            self.traces[phase] = elapsed_ms

    def set(self, phase: str, ms: int):
        self.traces[phase] = ms

    def finish(self) -> Dict[str, int]:
        """
        Freeze and return all traces. Once called, `total_ms` is locked
        so subsequent calls (e.g., during analytics logging) return the
        same search-pipeline latency value.
        """
        if not self._frozen:
            self._frozen_total_ms = int((time.time() - self.total_start) * 1000)
            self._frozen = True
        result = dict(self.traces)
        result["total_ms"] = self._frozen_total_ms
        return result
