from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Iterator

from src.utils.cuda_timer import CUDATimer


class InferenceProfiler:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        
        self.timings: dict[str, list[float]] = defaultdict(list)
        self._timer_pool: list[CUDATimer] = []
    
    def _get_timer(self) -> CUDATimer:
        if self._timer_pool:
            return self._timer_pool.pop()
        
        return CUDATimer()
    
    def _release_timer(self, timer: CUDATimer) -> None:
        self._timer_pool.append(timer)
    
    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        timer = self._get_timer()
        try:
            with timer:
                yield
        finally:
            self.timings[name].append(timer.elapsed)
            self._release_timer(timer)
    
    def get_metrics(self) -> dict[str, list[float]]:
        return dict(self.timings)
        