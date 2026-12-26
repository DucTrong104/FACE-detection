"""Qt Signal/Slot bridge for Kiosk workers and controller.

Uses native `PySide6.QtCore.QObject` + `Signal` so emissions from background worker threads
automatically marshal safely to the main UI thread via Qt's queued connections.
Falls back to a lightweight pure-Python signal implementation only when PySide6 is absent
(e.g., headless backend-only test environments).
"""

import threading
from typing import Any, Callable, List

try:
    from PySide6.QtCore import QObject, Signal

    PYSIDE6_AVAILABLE = True
except ImportError:  # pragma: no cover - fallback for non-UI environments
    QObject = object  # type: ignore[assignment]
    Signal = None  # type: ignore[assignment]
    PYSIDE6_AVAILABLE = False


class _FallbackSignal:
    """Minimal thread-safe signal fallback when PySide6 is unavailable."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._slots: List[Callable[[Any], None]] = []

    def connect(self, slot: Callable[[Any], None]) -> None:
        with self._lock:
            if slot not in self._slots:
                self._slots.append(slot)

    def disconnect(self, slot: Callable[[Any], None] = None) -> None:
        with self._lock:
            if slot is None:
                self._slots.clear()
            elif slot in self._slots:
                self._slots.remove(slot)

    def emit(self, *args: Any) -> None:
        with self._lock:
            slots = list(self._slots)
        for slot in slots:
            slot(*args)


if PYSIDE6_AVAILABLE:

    class KioskSignals(QObject):
        """Qt Signals bridging background Kiosk workers/controller to PySide6 UI slots."""

        frame_ready = Signal(object)
        camera_state_changed = Signal(object)
        recognition_ready = Signal(object)
        state_changed = Signal(object)
        worker_error = Signal(object)
        confirmation_required = Signal(object)
        confirmation_cancelled = Signal(object)
        attendance_completed = Signal(object)

        def __init__(self, parent=None) -> None:
            super().__init__(parent)

else:  # pragma: no cover

    class KioskSignals:  # type: ignore[no-redef]
        """Pure-Python fallback signal container with the same API as Qt KioskSignals."""

        def __init__(self, parent=None) -> None:
            self.frame_ready = _FallbackSignal()
            self.camera_state_changed = _FallbackSignal()
            self.recognition_ready = _FallbackSignal()
            self.state_changed = _FallbackSignal()
            self.worker_error = _FallbackSignal()
            self.confirmation_required = _FallbackSignal()
            self.confirmation_cancelled = _FallbackSignal()
            self.attendance_completed = _FallbackSignal()
