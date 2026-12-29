"""Cảnh báo chấm công: lưu và tra cứu các lượt bị gắn cờ."""

import threading
from typing import Any, Dict, List, Optional

from application.resources.resource_container import ResourceContainer
from application.services.models import ServiceResult
from core.attendance_alerts import AlertStore, Suspicion
from core.config import config


class AlertService:
    def __init__(self, resources: ResourceContainer):
        self._res = resources
        self._store: Optional[AlertStore] = None
        self._lock = threading.Lock()

    def _get_store(self) -> AlertStore:
        path = self._res.db.db_path
        if not isinstance(path, str):
            raise RuntimeError("Chưa có file dữ liệu chấm công.")
        with self._lock:
            if self._store is None or self._store.db_path != path:
                self._store = AlertStore(path, keep_days=config.ALERT_KEEP_DAYS)
            return self._store

    def _call(self, fn) -> ServiceResult[Any]:
        try:
            return ServiceResult.success(fn(self._get_store()))
        except Exception as exc:
            return ServiceResult.failure("ALERT_ERROR", f"Lỗi dữ liệu cảnh báo: {exc}")

    def record(self, item: Suspicion, frame: Any) -> ServiceResult[int]:
        return self._call(lambda s: s.add(item, frame))

    def list(self, only_unseen: bool = False) -> ServiceResult[List[Dict[str, Any]]]:
        return self._call(lambda s: s.list(only_unseen=only_unseen))

    def count_unseen(self) -> int:
        return self._call(lambda s: s.count_unseen()).data or 0

    def mark_seen(self, alert_id: int) -> ServiceResult[None]:
        return self._call(lambda s: s.mark_seen(alert_id))

    def delete(self, alert_id: int) -> ServiceResult[None]:
        return self._call(lambda s: s.delete(alert_id))
