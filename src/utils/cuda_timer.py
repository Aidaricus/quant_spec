import time
import torch
from contextlib import AbstractContextManager
from typing import Optional, Type


class CUDATimer(AbstractContextManager["CUDATimer"]):
    elapsed: float
    start_event: Optional[torch.cuda.Event]
    end_event: Optional[torch.cuda.Event]
    start_cpu: Optional[float]

    def __init__(self) -> None:
        self.elapsed = 0.0
        self.start_event = None
        self.end_event = None
        self.start_cpu = None

        if torch.cuda.is_available():
            self.start_event = torch.cuda.Event(enable_timing=True)
            self.end_event = torch.cuda.Event(enable_timing=True)

    def _start(self) -> None:
        self.elapsed = 0.0

        if torch.cuda.is_available():
            assert self.start_event is not None
            torch.cuda.synchronize()
            self.start_event.record()
        else:
            self.start_cpu = time.perf_counter()

    def _stop(self) -> float:
        if torch.cuda.is_available():
            assert self.start_event is not None and self.end_event is not None
            self.end_event.record()
            torch.cuda.synchronize()
            self.elapsed = self.start_event.elapsed_time(self.end_event) * 1e-3
        else:
            assert self.start_cpu is not None
            self.elapsed = time.perf_counter() - self.start_cpu

        return self.elapsed

    def __enter__(self) -> "CUDATimer":
        self._start()
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[object],
    ) -> None:
        self._stop()
