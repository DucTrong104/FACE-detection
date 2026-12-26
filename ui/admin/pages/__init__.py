"""Admin UI pages package (Phase 2)."""

from ui.admin.pages.attendance_page import AttendancePage
from ui.admin.pages.dashboard_page import DashboardPage
from ui.admin.pages.employees_page import EmployeesPage
from ui.admin.pages.placeholders import ADMIN_ROUTES, create_admin_pages
from ui.admin.pages.recognition_page import RecognitionPage
from ui.admin.pages.reports_page import ReportsPage
from ui.admin.pages.settings_page import SettingsPage

__all__ = [
    "ADMIN_ROUTES",
    "AttendancePage",
    "DashboardPage",
    "EmployeesPage",
    "RecognitionPage",
    "ReportsPage",
    "SettingsPage",
    "create_admin_pages",
]
