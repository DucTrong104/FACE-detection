"""Admin Dashboard controller sharing the single ResourceContainer."""

from typing import Any, Dict, List, Optional

import numpy as np

from application.resources.resource_container import ResourceContainer
from application.services.employee_service import EmployeeService
from application.services.models import EmployeeSummary, ServiceResult
from application.services.report_service import ReportService
from application.services.system_service import SystemService
from application.workers.report_worker import ReportWorker


class AdminController:
    """Controller cho màn hình Admin Dashboard (quản lý nhân viên & báo cáo chấm công)."""

    def __init__(self, resources: ResourceContainer):
        self.resources = resources
        self.system = SystemService(resources)
        self.employees = EmployeeService(resources)
        self.reports = ReportService(resources)
        self.report_worker = ReportWorker(self.reports)

    def get_dashboard_summary(self, target_date: Optional[str] = None) -> ServiceResult[Dict[str, Any]]:
        return self.reports.get_dashboard_summary(target_date=target_date)

    def list_employees(self) -> ServiceResult[List[EmployeeSummary]]:
        return self.employees.list_employees()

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

    def delete_employee(self, employee_id: str) -> ServiceResult[Dict[str, Any]]:
        return self.employees.delete_employee(employee_id=employee_id)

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
