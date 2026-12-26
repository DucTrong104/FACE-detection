"""Admin Dashboard routes & page factory (Phase 2)."""

from typing import List, Tuple

from PySide6.QtWidgets import QWidget

from application.controllers.admin_controller import AdminController
from ui.admin.pages.attendance_page import AttendancePage
from ui.admin.pages.dashboard_page import DashboardPage
from ui.admin.pages.employees_page import EmployeesPage
from ui.admin.pages.recognition_page import RecognitionPage
from ui.admin.pages.reports_page import ReportsPage
from ui.admin.pages.settings_page import SettingsPage

ADMIN_ROUTES: List[Tuple[str, str]] = [
    ("dashboard", "Tổng quan"),
    ("employees", "Nhân viên"),
    ("recognition", "Nhận diện"),
    ("attendance", "Chấm công"),
    ("reports", "Báo cáo"),
    ("settings", "Cài đặt"),
]


def create_admin_pages(controller: AdminController) -> dict[str, QWidget]:
    """Create the six Phase 2 Admin pages wired to AdminController."""
    return {
        "dashboard": DashboardPage(controller),
        "employees": EmployeesPage(controller),
        "recognition": RecognitionPage(controller),
        "attendance": AttendancePage(controller),
        "reports": ReportsPage(controller),
        "settings": SettingsPage(controller),
    }
