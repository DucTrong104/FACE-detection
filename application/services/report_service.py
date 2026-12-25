"""Reporting and export service sharing ResourceContainer (no extra Qdrant Local clients)."""

import math
from typing import Any, Dict, Optional

from application.resources.resource_container import ResourceContainer
from application.services.models import ServiceResult
from core.attendance_db import _today_vn


class ReportService:
    """Truy vấn thống kê, phân trang và xuất CSV dùng chung `AttendanceDB` + `VectorStore`."""

    def __init__(self, resources: ResourceContainer):
        self._res = resources

    def get_dashboard_summary(self, target_date: Optional[str] = None) -> ServiceResult[Dict[str, Any]]:
        day = target_date or _today_vn()
        try:
            stats = self._res.db.get_dashboard_stats(day)
        except Exception as exc:
            return ServiceResult.failure("DATABASE_ERROR", f"Lỗi thống kê chấm công: {exc}")

        total_employees: Optional[int]
        try:
            with self._res.qdrant_lock:
                total_employees = len(self._res.pipeline.store.get_all_employees())
        except Exception:
            total_employees = None

        stats["total_employees"] = total_employees
        return ServiceResult.success(stats)

    def query_attendance(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        search: Optional[str] = None,
        page: int = 1,
        page_size: int = 200,
    ) -> ServiceResult[Dict[str, Any]]:
        try:
            db = self._res.db
            total_records = db.count_records(start_date=start_date, end_date=end_date, search=search)
            total_pages = max(1, math.ceil(total_records / max(1, page_size)))
            safe_page = min(max(1, page), total_pages)
            offset = (safe_page - 1) * page_size
            records = db.query_records(
                start_date=start_date,
                end_date=end_date,
                search=search,
                limit=page_size,
                offset=offset,
            )
            return ServiceResult.success({
                "records": records,
                "page": safe_page,
                "page_size": page_size,
                "total_records": total_records,
                "total_pages": total_pages,
            })
        except Exception as exc:
            return ServiceResult.failure("DATABASE_ERROR", f"Lỗi truy vấn báo cáo: {exc}")

    def export_csv(
        self,
        output_path: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        search: Optional[str] = None,
    ) -> ServiceResult[int]:
        try:
            all_matching = self._res.db.query_records(
                start_date=start_date,
                end_date=end_date,
                search=search,
                limit=None,
            )
            if not self._res.db.export_csv(all_matching, output_path):
                return ServiceResult.failure("EXPORT_ERROR", f"Không thể ghi file CSV: {output_path}")
            return ServiceResult.success(len(all_matching), message=f"Đã xuất {len(all_matching)} bản ghi.")
        except Exception as exc:
            return ServiceResult.failure("EXPORT_ERROR", f"Lỗi xuất CSV: {exc}")
