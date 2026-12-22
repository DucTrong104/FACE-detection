"""Camera capture worker with exclusive ResourceContainer lease and deterministic shutdown."""

import threading
import time
from typing import Any, Callable, Optional

from loguru import logger

from application.resources.resource_container import ResourceContainer


class CameraWorker:
    """Đọc frame từ camera trên luồng nền, trả về qua callback `on_frame(frame, ts)`."""

    def __init__(
        self,
        resources: ResourceContainer,
        owner: str = "kiosk",
        on_frame: Optional[Callable[[Any, float], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        source: Any = None,
    ):
        self._res = resources
        self._owner = owner
        self._on_frame = on_frame
        self._on_error = on_error
        self._source = source

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._res.acquire_camera(self._owner, source=self._source)
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"CameraWorker-{self._owner}")
        self._thread.start()

    def _run(self) -> None:
        try:
            cap = self._res._camera
            while not self._stop_event.is_set() and cap is not None:
                ret, frame = cap.read()
                if not ret:
                    if self._on_error:
                        self._on_error("Mất kết nối camera.")
                    break
                ts = time.time()
                if self._on_frame:
                    self._on_frame(frame, ts)
        except Exception as exc:
            logger.exception(f"CameraWorker error: {exc}")
            if self._on_error:
                self._on_error(str(exc))
        finally:
            try:
                self._res.release_camera(self._owner)
            except Exception:
                pass

    def stop(self, timeout: float = 2.0) -> bool:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            alive = self._thread.is_alive()
            if not alive:
                self._thread = None
            return not alive
        return True
