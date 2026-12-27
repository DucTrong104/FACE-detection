"""Attendance business-logic service backed by shared AttendanceDB."""

from typing import Any, Dict, List, Optional

from application.resources.resource_container import ResourceContainer
from application.services.models import ServiceResult
from core.pipeline import RecognitionResult, RecognitionStatus


class AttendanceService:
    """Bảo toàn toàn bộ quy tắc chấm công (nhiều phiên/ngày, cooldown 5 phút, GMT+7)."""

    def __init__(self, resources: ResourceContainer):
        self._res = resources

    def next_action(self, employee_id: str) -> ServiceResult[str]:
        try:
            return ServiceResult.success(self._res.db.next_action(employee_id))
        except Exception as exc:
            return ServiceResult.failure("DATABASE_ERROR", f"Lỗi đọc phiên chấm công: {exc}")

    def record_attendance(
        self,
        employee_id: str,
        full_name: str,
        action_mode: str = "auto",
        verified_recognition: Optional[RecognitionResult] = None,
    ) -> ServiceResult[Dict[str, Any]]:
        if verified_recognition is not None:
            if verified_recognition.status != RecognitionStatus.RECOGNIZED:
                return ServiceResult.failure(
                    "UNVERIFIED_RECOGNITION",
                    f"Từ chối chấm công vì trạng thái nhận diện là '{verified_recognition.status.value}'.",
                )
            if verified_recognition.employee_id != employee_id:
                return ServiceResult.failure(
                    "IDENTITY_MISMATCH",
                    "Mã nhân viên chấm công không khớp kết quả nhận diện.",
                )

        extra = {}
        payload = getattr(getattr(verified_recognition, "match", None), "payload", None)
        if isinstance(payload, dict) and payload.get("employee_uuid"):
            extra["employee_uuid"] = str(payload["employee_uuid"])
        res = self._res.db.record(employee_id, full_name, action_mode=action_mode, **extra)
        action = res.get("action")
        if action in ("check_in", "check_out"):
            sync = getattr(self._res, "sync", None)
            if sync is not None:
                sync.notify()
            return ServiceResult.success(res, message=res.get("message", ""))
        if action == "error":
            return ServiceResult.failure("DATABASE_ERROR", res.get("message", "Lỗi cơ sở dữ liệu"), data=res)
        return ServiceResult.failure("ATTENDANCE_REJECTED", res.get("message", "Bị từ chối"), data=res)

    def check_in(
        self,
        employee_id: str,
        full_name: str,
        verified_recognition: Optional[RecognitionResult] = None,
    ) -> ServiceResult[Dict[str, Any]]:
        return self.record_attendance(
            employee_id,
            full_name,
            action_mode="check_in",
            verified_recognition=verified_recognition,
        )

    def check_out(
        self,
        employee_id: str,
        full_name: str,
        verified_recognition: Optional[RecognitionResult] = None,
    ) -> ServiceResult[Dict[str, Any]]:
        return self.record_attendance(
            employee_id,
            full_name,
            action_mode="check_out",
            verified_recognition=verified_recognition,
        )

    def get_today_records(self) -> ServiceResult[List[Dict[str, Any]]]:
        try:
            return ServiceResult.success(self._res.db.get_today())
        except Exception as exc:
            return ServiceResult.failure("DATABASE_ERROR", f"Lỗi đọc chấm công hôm nay: {exc}")

    def get_employee_history(self, employee_id: str, limit: int = 30) -> ServiceResult[List[Dict[str, Any]]]:
        try:
            return ServiceResult.success(self._res.db.get_by_employee(employee_id, limit=limit))
        except Exception as exc:
            return ServiceResult.failure("DATABASE_ERROR", f"Lỗi đọc lịch sử chấm công: {exc}")
