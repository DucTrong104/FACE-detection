"""Luồng nền đồng bộ với máy chủ trung tâm; không bao giờ làm chậm hay chặn việc chấm công."""

import random
import threading
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Dict, Optional

from loguru import logger

from application.services.sync_client import CentralClient, SyncConfigError, SyncUnavailable
from application.services.sync_service import SyncService
from core.attendance_db import AttendanceDB
from core.config import config
from core.vector_store import VectorStore

MAX_BACKOFF_SEC = 300.0


@dataclass(frozen=True)
class SyncStatus:
    state: str = "starting"  # starting | online | offline | config_error | error
    message: str = "Đang khởi động..."
    last_success: Optional[datetime] = None
    failures: int = 0
    clock_offset: Optional[float] = None
    counts: Dict[str, int] = field(default_factory=dict)


def backoff_delay(failures: int, base: float, jitter: float) -> float:
    """Thời gian chờ tăng gấp đôi sau mỗi lần lỗi, tối đa 5 phút, lệch ngẫu nhiên để 10 máy không dồn cùng lúc."""
    return min(MAX_BACKOFF_SEC, base * 2 ** min(failures, 10)) * (0.5 + jitter / 2)


class SyncWorker:
    def __init__(self, service: Optional[SyncService], interval: float = 10.0, config_error: str = ""):
        self.service = service
        self._interval = max(1.0, float(interval))
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._status = SyncStatus()
        if service is None:
            self._status = SyncStatus(state="config_error", message=config_error)

    @property
    def status(self) -> SyncStatus:
        counts = self.service.store.counts() if self.service else {}
        return replace(self._status, counts=counts)

    def start(self) -> None:
        if self.service is None or (self._thread and self._thread.is_alive()):
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="central-sync", daemon=True)
        self._thread.start()

    def notify(self) -> None:
        """Có dữ liệu mới: đồng bộ ngay, trừ khi đang chờ thử lại do lỗi."""
        if self._status.failures == 0:
            self._wake.set()

    def sync_now(self) -> None:
        """Người dùng bấm đồng bộ: bỏ qua thời gian chờ thử lại."""
        self._wake.set()

    def request_disable(self, employee_id: str) -> None:
        if self.service is not None:
            self.service.request_disable(employee_id)
            self.notify()

    def stop(self, timeout: float = 8.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                logger.warning("Luồng đồng bộ chưa dừng kịp; dữ liệu chưa gửi sẽ được gửi lần sau.")
        if self.service is not None:
            self.service.close()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            self.run_cycle()
            failures = self._status.failures
            self._wake.wait(backoff_delay(failures, self._interval, random.random()) if failures else self._interval)

    def run_cycle(self) -> None:
        prev = self._status
        try:
            result = self.service.run_once()
        except SyncUnavailable as exc:
            state, message = "offline", str(exc)
        except SyncConfigError as exc:
            state, message = "config_error", str(exc)
        except Exception as exc:
            logger.exception(f"Lỗi đồng bộ: {exc}")
            state, message = "error", str(exc)
        else:
            if prev.state != "online":
                logger.success("Đã kết nối máy chủ trung tâm.")
            self._status = SyncStatus(
                state="online",
                message="; ".join(result["errors"]) or "Đang đồng bộ bình thường.",
                last_success=datetime.now(),
                clock_offset=self.service.clock_offset,
            )
            return
        if (prev.state, prev.message) != (state, message):
            logger.warning(f"Đồng bộ tạm dừng ({state}): {message}")
        self._status = replace(
            prev, state=state, message=message, failures=prev.failures + 1, clock_offset=self.service.clock_offset
        )


def create_sync_service(db: AttendanceDB, store: VectorStore) -> SyncService:
    """Dựng SyncService từ cấu hình; ném SyncConfigError khi thiếu hoặc sai cấu hình."""
    from core.pipeline import delete_employee_images

    client = CentralClient(
        config.SYNC_SERVER_URL, config.SYNC_DEVICE_TOKEN, ca_file=config.SYNC_CA_FILE,
        allow_insecure_http=config.SYNC_ALLOW_INSECURE_HTTP,
    )
    return SyncService(db, store, client, on_removed=delete_employee_images)


def create_sync_worker(db: AttendanceDB, store: VectorStore) -> SyncWorker:
    """Cấu hình sai không được làm hỏng kiosk: worker vẫn được tạo để màn hình hiện lỗi."""
    service: Any = None
    error = ""
    try:
        service = create_sync_service(db, store)
    except SyncConfigError as exc:
        error = str(exc)
        logger.error(f"Không bật được đồng bộ: {error}")
    return SyncWorker(service, interval=config.SYNC_INTERVAL_SEC, config_error=error)
