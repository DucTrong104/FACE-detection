"""Admin Dashboard controller sharing the single ResourceContainer."""

import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

from application.resources.resource_container import ResourceContainer
from application.services.alert_service import AlertService
from application.services.employee_service import EmployeeService
from application.services.models import EmployeeSummary, ServiceResult, SystemHealth
from application.services.report_service import ReportService
from application.services.system_service import SystemService
from application.workers.enrollment_worker import EnrollmentWorker
from application.workers.report_worker import ReportWorker
from core.attendance_db import _fmt_duration, _today_vn
from core.camera_settings import save_camera_mirrored
from core.config import config
from core.validation import normalize_employee_id as _normalize_employee_id


class AdminController:
    """Controller cho màn hình Admin Dashboard (quản lý nhân viên, chấm công, báo cáo CSV & hệ thống)."""

    def __init__(self, resources: ResourceContainer):
        self.resources = resources
        self.system = SystemService(resources)
        self.employees = EmployeeService(resources)
        self.reports = ReportService(resources)
        self.alerts = AlertService(resources)
        self.report_worker = ReportWorker(self.reports)
        self._bg_threads: List[threading.Thread] = []
        self._thread_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Pure UI Helpers (giữ ui/admin/ không import trực tiếp core/ hay cv2)
    # ------------------------------------------------------------------

    @staticmethod
    def today_vn() -> str:
        return _today_vn()

    @staticmethod
    def format_duration(seconds: int) -> str:
        return _fmt_duration(max(0, int(seconds or 0)))

    @staticmethod
    def normalize_employee_id(raw_id: str) -> str:
        return _normalize_employee_id(raw_id)

    @staticmethod
    def get_runtime_config() -> Dict[str, Any]:
        """Trả về snapshot cấu hình chỉ đọc cho các trang Nhận diện & Cài đặt."""
        return {
            "model": str(config.INSIGHTFACE_MODEL),
            "active_provider": str(config.ACTIVE_PROVIDER),
            "providers": list(config.PROVIDERS),
            "embedding_dim": int(config.EMBEDDING_DIM),
            "similarity_threshold": float(config.SIMILARITY_THRESHOLD),
            "ambiguity_gap": float(config.AMBIGUITY_GAP),
            "top_k": int(config.TOP_K),
            "det_size": int(config.DET_SIZE),
            "det_thresh": float(config.DET_THRESH),
            "data_dir": str(config.DATA_DIR),
            "qdrant_mode": str(config.QDRANT_MODE),
            "qdrant_local_path": str(config.QDRANT_LOCAL_PATH),
            "qdrant_collection": str(config.QDRANT_COLLECTION),
            "model_dir": str(config.MODEL_DIR),
            "logs_dir": str(config.LOGS_DIR),
            "camera_source": str(config.CAMERA_SOURCE),
            "frame_width": int(config.FRAME_WIDTH),
            "frame_height": int(config.FRAME_HEIGHT),
        }

    @staticmethod
    def load_image_file(path: str) -> Optional[np.ndarray]:
        """Đọc ảnh hỗ trợ đường dẫn Unicode (tiếng Việt) trên Windows."""
        try:
            raw = np.fromfile(path, dtype=np.uint8)
            if raw.size == 0:
                return None
            return cv2.imdecode(raw, cv2.IMREAD_COLOR)
        except Exception:
            return None

    # ------------------------------------------------------------------
    # System / Health / Backup
    # ------------------------------------------------------------------

    @property
    def is_initialized(self) -> bool:
        return bool(getattr(self.resources, "is_initialized", False))

    def startup(self) -> ServiceResult[SystemHealth]:
        return self.system.startup()

    def startup_async(
        self,
        callback: Callable[[ServiceResult[SystemHealth]], None],
    ) -> threading.Thread:
        """Khởi tạo ResourceContainer trên luồng nền để không treo UI thread."""
        return self._run_bg("BackendStartupWorker", lambda: callback(self.startup()))

    def health_check(self) -> ServiceResult[SystemHealth]:
        return self.system.health_check()

    def backup_database(self, backup_dir: Optional[Path] = None) -> ServiceResult[Path]:
        return self.system.backup_database(backup_dir=backup_dir)

    # ------------------------------------------------------------------
    # Dashboard & Attendance Reports
    # ------------------------------------------------------------------

    def get_dashboard_summary(self, target_date: Optional[str] = None) -> ServiceResult[Dict[str, Any]]:
        return self.reports.get_dashboard_summary(target_date=target_date)

    def query_attendance(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        search: Optional[str] = None,
        page: int = 1,
        page_size: int = 200,
    ) -> ServiceResult[Dict[str, Any]]:
        return self.reports.query_attendance(
            start_date=start_date,
            end_date=end_date,
            search=search,
            page=page,
            page_size=page_size,
        )

    def query_attendance_async(
        self,
        callback: Callable[[ServiceResult[Any]], None],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        search: Optional[str] = None,
        page: int = 1,
        page_size: int = 200,
    ) -> threading.Thread:
        return self.report_worker.run_query_async(
            callback=callback,
            start_date=start_date,
            end_date=end_date,
            search=search,
            page=page,
            page_size=page_size,
        )

    def export_attendance_csv(
        self,
        output_path: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        search: Optional[str] = None,
    ) -> ServiceResult[int]:
        return self.reports.export_csv(
            output_path=output_path,
            start_date=start_date,
            end_date=end_date,
            search=search,
        )

    def export_attendance_csv_async(
        self,
        output_path: str,
        callback: Callable[[ServiceResult[int]], None],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        search: Optional[str] = None,
    ) -> threading.Thread:
        return self.report_worker.run_export_async(
            output_path=output_path,
            callback=callback,
            start_date=start_date,
            end_date=end_date,
            search=search,
        )

    # ------------------------------------------------------------------
    # Cảnh báo chấm công
    # ------------------------------------------------------------------

    alert_keep_days = config.ALERT_KEEP_DAYS

    def list_alerts(self, only_unseen: bool = False) -> ServiceResult[List[Dict[str, Any]]]:
        return self.alerts.list(only_unseen=only_unseen)

    def count_unseen_alerts(self) -> int:
        return self.alerts.count_unseen() if self.is_initialized else 0

    def mark_alert_seen(self, alert_id: int) -> ServiceResult[None]:
        return self.alerts.mark_seen(alert_id)

    def delete_alert(self, alert_id: int) -> ServiceResult[None]:
        return self.alerts.delete(alert_id)

    # ------------------------------------------------------------------
    # Employee CRUD
    # ------------------------------------------------------------------

    def validate_employee_input(
        self,
        employee_id: str,
        full_name: str,
        samples: int = 1,
    ) -> ServiceResult[str]:
        return self.employees.validate_employee_input(
            employee_id=employee_id,
            full_name=full_name,
            samples=samples,
        )

    def list_employees(self) -> ServiceResult[List[EmployeeSummary]]:
        return self.employees.list_employees()

    def find_duplicate_faces(self) -> ServiceResult[List[Dict[str, Any]]]:
        return self.employees.find_duplicate_faces()

    def get_sync_snapshot(self) -> Dict[str, Any]:
        """Trạng thái đồng bộ của máy này (chỉ đọc SQLite, không gọi mạng)."""
        sync = self.resources.sync if self.is_initialized else None
        if sync is None:
            return {"enabled": False}
        status = sync.status
        employees = sync.service.store.employees() if sync.service else []
        return {
            "enabled": True,
            "state": status.state,
            "message": status.message,
            "last_success": status.last_success.strftime("%H:%M:%S") if status.last_success else None,
            "clock_offset": status.clock_offset,
            "counts": status.counts,
            "rejected": [e for e in employees if e["status"] == "rejected"],
        }

    def sync_now(self) -> None:
        sync = self.resources.sync if self.is_initialized else None
        if sync is not None:
            sync.sync_now()

    def get_central_overview(self) -> ServiceResult[Dict[str, Any]]:
        """Tình trạng mọi thiết bị trên máy chủ (gọi mạng: chạy ở luồng nền, cần quyền 'monitor')."""
        sync = self.resources.sync if self.is_initialized else None
        if sync is None or sync.service is None:
            return ServiceResult.failure("SYNC_DISABLED", "Chưa bật đồng bộ.")
        try:
            return ServiceResult.success(sync.service.central_overview())
        except Exception as exc:
            return ServiceResult.failure("CENTRAL_UNAVAILABLE", str(exc))

    def get_employee_detail(self, employee_id: str) -> ServiceResult[Dict[str, Any]]:
        return self.employees.get_employee_detail(employee_id=employee_id)

    def register_employee(
        self,
        employee_id: str,
        full_name: str,
        images: List[np.ndarray],
        min_samples: int = 1,
        embeddings: Optional[List[np.ndarray]] = None,
        replace_existing: bool = False,
    ) -> ServiceResult[Dict[str, Any]]:
        return self.employees.register_employee(
            employee_id=employee_id,
            full_name=full_name,
            images=images,
            min_samples=min_samples,
            embeddings=embeddings,
            replace_existing=replace_existing,
        )

    def replace_employee(
        self,
        employee_id: str,
        full_name: str,
        images: List[np.ndarray],
        min_samples: int = 1,
        embeddings: Optional[List[np.ndarray]] = None,
    ) -> ServiceResult[Dict[str, Any]]:
        return self.employees.replace_employee(
            employee_id=employee_id,
            full_name=full_name,
            images=images,
            min_samples=min_samples,
            embeddings=embeddings,
        )

    def _run_bg(self, name: str, fn: Callable[[], None]) -> threading.Thread:
        t = threading.Thread(target=fn, daemon=True, name=name)
        with self._thread_lock:
            self._bg_threads = [x for x in self._bg_threads if x.is_alive()]
            self._bg_threads.append(t)
        t.start()
        return t

    def create_enrollment_worker(self, on_frame_payload, on_progress, on_error) -> EnrollmentWorker:
        return EnrollmentWorker(self.resources, on_frame_payload, on_progress, on_error)

    def toggle_camera_mirrored(self, images: List[np.ndarray]) -> List[np.ndarray]:
        """Đảo thiết lập trái/phải của camera, lưu lại và lật các ảnh vừa chụp cho khớp."""
        mirrored = not self.resources.camera_mirrored
        save_camera_mirrored(mirrored)
        self.resources.camera_mirrored = mirrored
        return [np.ascontiguousarray(img[:, ::-1]) for img in images]

    def register_employee_async(
        self,
        employee_id: str,
        full_name: str,
        image_paths: List[str],
        callback: Callable[[ServiceResult[Dict[str, Any]]], None],
        min_samples: int = 1,
        replace_existing: bool = False,
        captured_images: Optional[List[np.ndarray]] = None,
    ) -> threading.Thread:
        """Đọc ảnh và đăng ký/thay thế nhân viên trên luồng nền để không treo UI thread."""
        def _task() -> None:
            images: List[np.ndarray] = list(captured_images or [])
            bad_files: List[str] = []
            for p in image_paths:
                img = self.load_image_file(p)
                if img is None:
                    bad_files.append(Path(p).name)
                else:
                    images.append(img)
            if bad_files:
                callback(ServiceResult.failure(
                    "INVALID_IMAGE",
                    f"Không thể đọc các file ảnh: {', '.join(bad_files)}",
                ))
                return
            if not images:
                callback(ServiceResult.failure("NO_IMAGES", "Không có ảnh hợp lệ để đăng ký."))
                return
            if not self.is_initialized:
                startup_res = self.startup()
                if not startup_res.ok:
                    callback(ServiceResult.failure(
                        startup_res.error_code or "STARTUP_FAILED",
                        startup_res.message or "Không thể khởi tạo backend.",
                    ))
                    return
            if replace_existing:
                res = self.replace_employee(
                    employee_id=employee_id,
                    full_name=full_name,
                    images=images,
                    min_samples=min_samples,
                )
            else:
                res = self.register_employee(
                    employee_id=employee_id,
                    full_name=full_name,
                    images=images,
                    min_samples=min_samples,
                )
            callback(res)

        return self._run_bg("EmployeeRegisterWorker", _task)

    def delete_employee(
        self,
        employee_id: str,
        data_dir: Optional[str] = None,
    ) -> ServiceResult[Dict[str, Any]]:
        return self.employees.delete_employee(employee_id=employee_id, data_dir=data_dir)
