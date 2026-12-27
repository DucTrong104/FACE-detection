"""Camera capture worker with exclusive ResourceContainer lease, fault handling, and safe shutdown."""

import threading
import time
from typing import Any, Callable, Optional

import numpy as np
from loguru import logger

from application.resources.resource_container import ResourceContainer
from application.workers.kiosk_models import (
    CameraFramePayload,
    CameraState,
    WorkerErrorCode,
    WorkerErrorEvent,
)
from application.workers.kiosk_signals import KioskSignals


class CameraWorker:
    """Capture camera frames on a background thread using the shared ResourceContainer.

    Backward-compatible with `on_frame(frame_bgr, ts)` and `on_error(msg)`, while also
    emitting structured `CameraFramePayload`, `CameraState`, and `WorkerErrorEvent`
    via callbacks and/or Qt `KioskSignals`.
    """

    def __init__(
        self,
        resources: ResourceContainer,
        owner: str = "kiosk",
        on_frame: Optional[Callable[[Any, float], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        source: Any = None,
        on_frame_payload: Optional[Callable[[CameraFramePayload], None]] = None,
        on_raw_frame: Optional[Callable[[Any, float, int], None]] = None,
        on_error_event: Optional[Callable[[WorkerErrorEvent], None]] = None,
        on_state_change: Optional[Callable[[CameraState], None]] = None,
        signals: Optional[KioskSignals] = None,
        max_consecutive_read_failures: int = 5,
        auto_reconnect: bool = False,
        reconnect_interval_sec: float = 1.5,
        max_reconnect_attempts: int = 3,
        mirror_display: bool = True,
        target_fps: float = 30.0,
    ):
        self._res = resources
        self._owner = owner
        self._on_frame = on_frame
        self._on_error = on_error
        self._source = source
        self._on_frame_payload = on_frame_payload
        self._on_raw_frame = on_raw_frame
        self._on_error_event = on_error_event
        self._on_state_change = on_state_change
        self._signals = signals
        self._max_consecutive_read_failures = max(1, int(max_consecutive_read_failures))
        self._auto_reconnect = bool(auto_reconnect)
        self._reconnect_interval_sec = max(0.05, float(reconnect_interval_sec))
        self._max_reconnect_attempts = max(0, int(max_reconnect_attempts))
        self._mirror_display = bool(mirror_display)
        self._frame_interval_sec = (1.0 / float(target_fps)) if target_fps and target_fps > 0 else 0.0

        self._lifecycle_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._state: CameraState = CameraState.STOPPED
        self._sequence: int = 0
        self._last_error: Optional[WorkerErrorEvent] = None

    @property
    def is_running(self) -> bool:
        with self._lifecycle_lock:
            return self._thread is not None and self._thread.is_alive()

    @property
    def state(self) -> CameraState:
        with self._lifecycle_lock:
            return self._state

    @property
    def sequence_number(self) -> int:
        with self._lifecycle_lock:
            return self._sequence

    @property
    def last_error(self) -> Optional[WorkerErrorEvent]:
        with self._lifecycle_lock:
            return self._last_error

    def _set_state(self, new_state: CameraState) -> None:
        with self._lifecycle_lock:
            if self._state == new_state:
                return
            self._state = new_state
        if self._on_state_change is not None:
            try:
                self._on_state_change(new_state)
            except Exception as exc:
                logger.warning(f"CameraWorker state callback error: {exc}")
        if self._signals is not None:
            try:
                self._signals.camera_state_changed.emit(new_state)
            except Exception as exc:
                logger.warning(f"CameraWorker state signal emit error: {exc}")

    def _emit_error(self, code: WorkerErrorCode, detail: str, recoverable: bool = True) -> None:
        event = WorkerErrorEvent(
            code=code,
            detail=detail,
            recoverable=recoverable,
            timestamp=time.time(),
        )
        with self._lifecycle_lock:
            self._last_error = event
        if self._on_error_event is not None:
            try:
                self._on_error_event(event)
            except Exception as exc:
                logger.warning(f"CameraWorker error_event callback failed: {exc}")
        if self._on_error is not None:
            try:
                self._on_error(detail)
            except Exception as exc:
                logger.warning(f"CameraWorker legacy error callback failed: {exc}")
        if self._signals is not None:
            try:
                self._signals.worker_error.emit(event)
            except Exception as exc:
                logger.warning(f"CameraWorker error signal emit failed: {exc}")

    def _to_display_rgb(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 3 and frame.shape[2] >= 3:
            if self._mirror_display:
                return np.ascontiguousarray(frame[:, ::-1, 2::-1])
            return np.ascontiguousarray(frame[:, :, 2::-1])
        return np.ascontiguousarray(frame[:, ::-1] if self._mirror_display and frame.ndim == 2 else frame)

    def _safe_release_camera(self) -> None:
        try:
            if self._res.camera_owner == self._owner:
                self._res.release_camera(self._owner)
        except Exception as exc:
            logger.warning(f"CameraWorker release_camera({self._owner}) raised: {exc}")

    def start(self) -> None:
        """Start background camera acquisition and frame loop without blocking caller thread."""
        with self._lifecycle_lock:
            if self.is_running:
                return
            self._stop_event.clear()
            self._last_error = None
            self._set_state(CameraState.STARTING)
            self._thread = threading.Thread(
                target=self._run,
                daemon=True,
                name=f"CameraWorker-{self._owner}",
            )
            self._thread.start()

    def reconnect(self, timeout: float = 2.0) -> None:
        """Cleanly stop any active capture loop and re-acquire camera on a fresh worker thread."""
        self.stop(timeout=timeout)
        self.start()

    def _acquire_handle(self) -> Any:
        try:
            return self._res.acquire_camera(self._owner, source=self._source)
        except Exception as exc:
            current_owner = None
            try:
                current_owner = self._res.camera_owner
            except Exception:
                current_owner = None
            code = (
                WorkerErrorCode.CAMERA_IN_USE
                if current_owner is not None and current_owner != self._owner
                else WorkerErrorCode.CAMERA_OPEN_FAILED
            )
            logger.error(f"CameraWorker failed to acquire camera (code={code.value}): {exc}")
            self._emit_error(code, str(exc), recoverable=True)
            return None

    def _run(self) -> None:
        reconnect_attempts = 0
        ended_with_error = False

        try:
            while not self._stop_event.is_set():
                cap = self._acquire_handle()
                if cap is None:
                    if (
                        self._auto_reconnect
                        and reconnect_attempts < self._max_reconnect_attempts
                        and not self._stop_event.is_set()
                    ):
                        reconnect_attempts += 1
                        self._set_state(CameraState.RECONNECTING)
                        if self._stop_event.wait(self._reconnect_interval_sec):
                            break
                        continue
                    ended_with_error = True
                    self._set_state(CameraState.ERROR)
                    break

                reconnect_attempts = 0
                consecutive_failures = 0
                self._set_state(CameraState.RUNNING)

                disconnected = False
                while not self._stop_event.is_set():
                    t_loop = time.monotonic()
                    try:
                        ret, frame = cap.read()
                    except Exception as exc:
                        logger.error(f"CameraWorker read() raised: {exc}")
                        ret, frame = False, None

                    if not ret or frame is None or getattr(frame, "size", 0) == 0:
                        consecutive_failures += 1
                        if consecutive_failures >= self._max_consecutive_read_failures:
                            self._emit_error(
                                WorkerErrorCode.CAMERA_DISCONNECTED,
                                f"Camera disconnected after {consecutive_failures} consecutive read failures.",
                                recoverable=True,
                            )
                            disconnected = True
                            break
                        if self._stop_event.wait(0.02):
                            break
                        continue

                    consecutive_failures = 0
                    if getattr(self._res, "camera_mirrored", False) is True:
                        # Đưa về ảnh gốc chưa lật để mọi bước sau dùng chung một quy ước trái/phải
                        frame = np.ascontiguousarray(frame[:, ::-1])
                    ts = time.time()
                    with self._lifecycle_lock:
                        self._sequence += 1
                        seq = self._sequence

                    if self._on_raw_frame is not None:
                        try:
                            self._on_raw_frame(frame, ts, seq)
                        except Exception as exc:
                            logger.warning(f"CameraWorker on_raw_frame callback error: {exc}")

                    if self._on_frame is not None:
                        try:
                            self._on_frame(frame, ts)
                        except Exception as exc:
                            logger.warning(f"CameraWorker on_frame callback error: {exc}")

                    if self._on_frame_payload is not None or self._signals is not None:
                        h, w = frame.shape[:2]
                        payload = CameraFramePayload(
                            frame_rgb=self._to_display_rgb(frame),
                            frame_w=int(w),
                            frame_h=int(h),
                            timestamp=ts,
                            sequence_number=seq,
                        )
                        if self._on_frame_payload is not None:
                            try:
                                self._on_frame_payload(payload)
                            except Exception as exc:
                                logger.warning(f"CameraWorker on_frame_payload callback error: {exc}")
                        if self._signals is not None:
                            try:
                                self._signals.frame_ready.emit(payload)
                            except Exception as exc:
                                logger.warning(f"CameraWorker frame_ready signal emit error: {exc}")

                    if self._frame_interval_sec > 0.0:
                        elapsed = time.monotonic() - t_loop
                        sleep_for = self._frame_interval_sec - elapsed
                        if sleep_for > 0.001:
                            if self._stop_event.wait(sleep_for):
                                break

                self._safe_release_camera()

                if not disconnected or self._stop_event.is_set():
                    break

                if self._auto_reconnect and reconnect_attempts < self._max_reconnect_attempts:
                    reconnect_attempts += 1
                    self._set_state(CameraState.RECONNECTING)
                    if self._stop_event.wait(self._reconnect_interval_sec):
                        break
                    continue

                ended_with_error = True
                self._set_state(CameraState.ERROR)
                break
        except Exception as exc:
            ended_with_error = True
            logger.exception(f"CameraWorker unexpected error: {exc}")
            self._emit_error(WorkerErrorCode.UNKNOWN_ERROR, str(exc), recoverable=True)
            self._set_state(CameraState.ERROR)
        finally:
            self._safe_release_camera()
            if not ended_with_error or self._stop_event.is_set():
                self._set_state(CameraState.STOPPED)

    def stop(self, timeout: float = 2.0) -> bool:
        """Stop the camera loop, join the background thread, and guarantee camera release."""
        self._stop_event.set()
        with self._lifecycle_lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
            alive = thread.is_alive()
            if not alive:
                with self._lifecycle_lock:
                    if self._thread is thread:
                        self._thread = None
                self._safe_release_camera()
                self._set_state(CameraState.STOPPED)
            return not alive
        self._safe_release_camera()
        self._set_state(CameraState.STOPPED)
        return True
