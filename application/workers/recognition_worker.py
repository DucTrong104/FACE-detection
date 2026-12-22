"""Asynchronous face recognition worker with latest-frame-wins queue and error backoff."""

import threading
import time
from typing import Any, Callable, Optional, Tuple

from loguru import logger

from application.services.models import ServiceResult
from application.services.recognition_service import RecognitionService


class RecognitionWorker:
    """Xử lý frame mới nhất trên luồng nền, không làm nghẽn luồng UI."""

    def __init__(
        self,
        recognition_service: RecognitionService,
        on_result: Optional[Callable[[ServiceResult, float, int], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        max_consecutive_errors: int = 10,
    ):
        self._svc = recognition_service
        self._on_result = on_result
        self._on_error = on_error
        self._max_consecutive_errors = max_consecutive_errors

        self._frame_lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._pending: Optional[Tuple[Any, float]] = None
        self._seq: int = 0
        self._thread: Optional[threading.Thread] = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._new_frame_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="RecognitionWorker")
        self._thread.start()

    def submit_frame(self, frame: Any, captured_at: Optional[float] = None) -> None:
        ts = captured_at if captured_at is not None else time.time()
        with self._frame_lock:
            self._pending = (frame.copy(), ts)
        self._new_frame_event.set()

    def _run(self) -> None:
        consecutive_errors = 0
        while not self._stop_event.is_set():
            if not self._new_frame_event.wait(timeout=0.1):
                continue
            self._new_frame_event.clear()
            if self._stop_event.is_set():
                break

            with self._frame_lock:
                pending = self._pending
                self._pending = None
            if pending is None:
                continue

            frame, ts = pending
            try:
                res = self._svc.recognize_frame(frame, captured_at=ts)
                self._seq += 1
                consecutive_errors = 0
                if self._on_result:
                    self._on_result(res, ts, self._seq)
            except Exception as exc:
                consecutive_errors += 1
                logger.exception(f"RecognitionWorker error ({consecutive_errors}/{self._max_consecutive_errors}): {exc}")
                if self._on_error:
                    self._on_error(str(exc))
                if consecutive_errors >= self._max_consecutive_errors:
                    break
                time.sleep(0.1)

    def stop(self, timeout: float = 2.0) -> bool:
        self._stop_event.set()
        self._new_frame_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            alive = self._thread.is_alive()
            if not alive:
                self._thread = None
            return not alive
        return True
