"""Employee management service backed by shared ResourceContainer."""

from typing import Any, Dict, List, Optional

import numpy as np

from application.resources.resource_container import ResourceContainer
from application.services.models import EmployeeSummary, ServiceResult
from core.pipeline import RegistrationOutcome, RegistrationStatus
from core.validation import (
    normalize_employee_id,
    validate_employee_id,
    validate_full_name,
    validate_sample_count,
)


class EmployeeService:
    """Quản lý đăng ký, thay thế, xóa và tra cứu nhân viên qua pipeline dùng chung."""

    def __init__(self, resources: ResourceContainer):
        self._res = resources

    def validate_employee_input(
        self,
        employee_id: str,
        full_name: str,
        samples: int = 1,
    ) -> ServiceResult[str]:
        ok_id, msg_id = validate_employee_id(employee_id)
        if not ok_id:
            return ServiceResult.failure("INVALID_EMPLOYEE_ID", msg_id)
        ok_name, msg_name = validate_full_name(full_name)
        if not ok_name:
            return ServiceResult.failure("INVALID_FULL_NAME", msg_name)
        ok_cnt, msg_cnt = validate_sample_count(samples)
        if not ok_cnt:
            return ServiceResult.failure("INVALID_SAMPLE_COUNT", msg_cnt)
        return ServiceResult.success(normalize_employee_id(employee_id))

    def list_employees(self) -> ServiceResult[List[EmployeeSummary]]:
        try:
            with self._res.qdrant_lock:
                raw = self._res.pipeline.store.get_all_employees()
            items = [
                EmployeeSummary(
                    employee_id=str(r.get("employee_id", "")),
                    full_name=str(r.get("full_name", "")),
                    sample_count=int(r.get("sample_count", 0)),
                    model_version=str(r.get("model_version", "")),
                )
                for r in raw
            ]
            items.sort(key=lambda e: e.employee_id)
            return ServiceResult.success(items)
        except Exception as exc:
            return ServiceResult.failure("QDRANT_UNAVAILABLE", f"Không thể đọc danh sách nhân viên: {exc}")

    def find_duplicate_faces(self) -> ServiceResult[List[Dict[str, Any]]]:
        """Tìm các cặp mã nhân viên có vẻ là cùng một khuôn mặt (nguyên nhân gây 'Chưa rõ danh tính')."""
        try:
            return ServiceResult.success(self._res.pipeline.store.find_duplicate_employees())
        except Exception as exc:
            return ServiceResult.failure("QDRANT_UNAVAILABLE", f"Không thể quét trùng khuôn mặt: {exc}")

    def get_employee_detail(self, employee_id: str) -> ServiceResult[Dict[str, Any]]:
        ok_id, msg_id = validate_employee_id(employee_id)
        if not ok_id:
            return ServiceResult.failure("INVALID_EMPLOYEE_ID", msg_id)
        norm_id = normalize_employee_id(employee_id)
        try:
            with self._res.qdrant_lock:
                points = self._res.pipeline.store.get_employee_points(norm_id)
                meta = self._res.pipeline.store.get_employee_meta(norm_id)
            if not points and not meta:
                return ServiceResult.failure("NOT_FOUND", f"Không tìm thấy nhân viên '{norm_id}'.")
            return ServiceResult.success({
                "employee_id": norm_id,
                "full_name": (meta or {}).get("full_name") or (points[0].get("full_name", "") if points else ""),
                "sample_count": len(points),
                "metadata": meta,
                "points": points,
            })
        except Exception as exc:
            return ServiceResult.failure("QDRANT_UNAVAILABLE", f"Lỗi truy vấn chi tiết '{norm_id}': {exc}")

    def register_employee(
        self,
        employee_id: str,
        full_name: str,
        images: List[np.ndarray],
        min_samples: int = 1,
        embeddings: Optional[List[np.ndarray]] = None,
        allow_existing: bool = False,
        replace_existing: bool = False,
    ) -> ServiceResult[Dict[str, Any]]:
        try:
            # Pipeline tự khóa phần ghi (acquire_registration_lock); không giữ qdrant_lock
            # suốt lúc trích xuất ảnh để Dashboard và Kiosk vẫn phản hồi.
            pipeline = self._res.pipeline
            if hasattr(pipeline, "register_employee_structured"):
                outcome: RegistrationOutcome = pipeline.register_employee_structured(
                    employee_id=employee_id,
                    full_name=full_name,
                    images=images,
                    min_samples=min_samples,
                    embeddings=embeddings,
                    allow_existing=allow_existing,
                    replace_existing=replace_existing,
                )
            else:
                ok, msg = pipeline.register_employee(
                    employee_id=employee_id,
                    full_name=full_name,
                    images=images,
                    min_samples=min_samples,
                    embeddings=embeddings,
                    allow_existing=allow_existing,
                    replace_existing=replace_existing,
                )
                outcome = RegistrationOutcome(
                    status=RegistrationStatus.ACTIVATED if ok else RegistrationStatus.FAILED_NOT_ACTIVATED,
                    ok=ok,
                    message=msg,
                    employee_id=normalize_employee_id(employee_id),
                )
            payload = {
                "employee_id": outcome.employee_id or normalize_employee_id(employee_id),
                "full_name": full_name.strip(),
                "registration_status": outcome.status.value,
                "is_activated": outcome.is_activated,
                "active_generation": outcome.active_generation,
                "retired_generations": outcome.retired_generations,
                "warning": outcome.warning,
                "error": outcome.error,
            }
            if outcome.status != RegistrationStatus.ACTIVATED:
                return ServiceResult.failure(
                    outcome.status.value.upper(),
                    outcome.message,
                    data=payload,
                )
            sync = getattr(self._res, "sync", None)
            if sync is not None:
                sync.notify()
            return ServiceResult.success(payload, message=outcome.message)
        except Exception as exc:
            return ServiceResult.failure("REGISTRATION_ERROR", f"Lỗi đăng ký nhân viên: {exc}")

    def replace_employee(
        self,
        employee_id: str,
        full_name: str,
        images: List[np.ndarray],
        min_samples: int = 1,
        embeddings: Optional[List[np.ndarray]] = None,
    ) -> ServiceResult[Dict[str, Any]]:
        return self.register_employee(
            employee_id=employee_id,
            full_name=full_name,
            images=images,
            min_samples=min_samples,
            embeddings=embeddings,
            replace_existing=True,
        )

    def delete_employee(
        self,
        employee_id: str,
        data_dir: Optional[str] = None,
    ) -> ServiceResult[Dict[str, Any]]:
        ok_id, msg_id = validate_employee_id(employee_id)
        if not ok_id:
            return ServiceResult.failure("INVALID_EMPLOYEE_ID", msg_id)
        norm_id = normalize_employee_id(employee_id)
        try:
            sync = getattr(self._res, "sync", None)
            if sync is not None:
                # Ghi ý định trước khi xóa, để mất điện giữa chừng vẫn vô hiệu hóa được trên mọi máy
                sync.request_disable(norm_id)
            with self._res.qdrant_lock:
                del_vecs, del_imgs = self._res.pipeline.delete_employee_data(norm_id, data_dir=data_dir)
            if del_vecs == 0 and not del_imgs:
                return ServiceResult.failure("NOT_FOUND", f"Không tìm thấy dữ liệu của nhân viên '{norm_id}'.")
            return ServiceResult.success(
                {"employee_id": norm_id, "deleted_vectors": del_vecs, "deleted_images": del_imgs},
                message=f"Đã xóa {del_vecs} vector của '{norm_id}'.",
            )
        except Exception as exc:
            return ServiceResult.failure("DELETE_ERROR", f"Không thể xóa '{norm_id}': {exc}")
