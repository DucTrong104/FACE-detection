"""System lifecycle, health check, and backup orchestration service."""

from pathlib import Path
from typing import Optional

from application.resources.resource_container import ResourceContainer
from application.services.models import ServiceResult, SystemHealth
from core.backup import backup_sqlite
from core.resource_monitor import get_process_memory_mb


class SystemService:
    """Điều phối khởi động, kiểm tra sức khỏe, sao lưu và tắt hệ thống an toàn."""

    def __init__(self, resources: ResourceContainer):
        self._res = resources

    def startup(self) -> ServiceResult[SystemHealth]:
        try:
            self._res.initialize()
            return self.health_check()
        except Exception as exc:
            return ServiceResult.failure("STARTUP_FAILED", f"Không thể khởi động hệ thống: {exc}")

    def shutdown(self) -> ServiceResult[None]:
        try:
            self._res.shutdown()
            return ServiceResult.success(message="Hệ thống đã tắt an toàn.")
        except Exception as exc:
            return ServiceResult.failure("SHUTDOWN_ERROR", f"Lỗi khi tắt hệ thống: {exc}")

    def health_check(self) -> ServiceResult[SystemHealth]:
        initialized = self._res.is_initialized
        qdrant_ok = False
        sqlite_ok = False
        models_ok = False
        details = {}

        if initialized:
            try:
                with self._res.qdrant_lock:
                    details["qdrant_vectors"] = self._res.pipeline.store.count()
                qdrant_ok = True
            except Exception as exc:
                details["qdrant_error"] = str(exc)

            try:
                self._res.db.count_records()
                sqlite_ok = True
            except Exception as exc:
                details["sqlite_error"] = str(exc)

            models_ok = bool(
                getattr(self._res.pipeline.detector, "_initialized", False)
                and getattr(self._res.pipeline.recognizer, "_initialized", False)
            )

        health = SystemHealth(
            initialized=initialized,
            qdrant_ok=qdrant_ok,
            sqlite_ok=sqlite_ok,
            models_ok=models_ok,
            ram_mb=get_process_memory_mb(),
            camera_owner=self._res.camera_owner,
            details=details,
        )
        if not (initialized and qdrant_ok and sqlite_ok and models_ok):
            return ServiceResult.failure("UNHEALTHY", "Một hoặc nhiều thành phần chưa sẵn sàng.", data=health)
        return ServiceResult.success(health)

    def backup_database(self, backup_dir: Optional[Path] = None) -> ServiceResult[Path]:
        if not self._res.is_initialized:
            return ServiceResult.failure("NOT_INITIALIZED", "Hệ thống chưa khởi tạo.")
        try:
            dest = (
                backup_sqlite(source_db=Path(self._res.db.db_path), backup_dir=backup_dir)
                if backup_dir is not None
                else backup_sqlite(source_db=Path(self._res.db.db_path))
            )
            return ServiceResult.success(dest, message=f"Đã sao lưu SQLite tới {dest}")
        except Exception as exc:
            return ServiceResult.failure("BACKUP_FAILED", f"Sao lưu thất bại: {exc}")
