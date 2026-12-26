"""Unified PySide6 MainWindow hosting Admin and Kiosk views over one ResourceContainer."""

from typing import Optional

from PySide6.QtCore import Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QDialog, QMainWindow, QStackedWidget

from application.controllers.admin_controller import AdminController
from application.controllers.kiosk_controller import KioskController
from application.resources.resource_container import ResourceContainer
from application.services.auth_service import AdminAuthService
from ui.admin.main_window import AdminWindow
from ui.components.auth_dialog import AdminAuthDialog
from ui.kiosk.kiosk_window import KioskWindow


class MainWindow(QMainWindow):
    """Top-level application window sharing a single ResourceContainer."""

    _backend_ready = Signal(object)

    def __init__(
        self,
        resources: ResourceContainer,
        initial_mode: str = "admin",
        parent=None,
        auth: Optional[AdminAuthService] = None,
    ):
        super().__init__(parent)
        self.auth = auth
        self.resources = resources
        self._shut_down = False
        self._backend_startup_in_flight = False

        self.setWindowTitle("Hệ thống Chấm công Khuôn mặt")
        self.resize(1200, 760)

        self.admin_controller = AdminController(resources)
        self.kiosk_controller = KioskController(resources)

        self.stack = QStackedWidget()
        self.admin_window = AdminWindow(self.admin_controller)
        self.kiosk_window = KioskWindow(self.kiosk_controller)

        self.stack.addWidget(self.admin_window)
        self.stack.addWidget(self.kiosk_window)
        self.setCentralWidget(self.stack)

        self._backend_ready.connect(self._on_backend_ready)
        self.admin_window.switch_to_kiosk.connect(lambda: self.show_mode("kiosk"))
        self.kiosk_window.switch_to_admin.connect(self.request_admin)

        # Có mật khẩu quản trị thì luôn mở ở Kiosk; vào Admin phải đăng nhập.
        self.show_mode("kiosk" if auth is not None else initial_mode)

    def start_backend_async(self) -> None:
        """Khởi tạo backend dùng chung trên luồng nền sau khi UI đã hiển thị."""
        if self._shut_down:
            return
        if self.admin_controller.is_initialized:
            self.admin_window.refresh_current_page()
            self.kiosk_controller.refresh_backend_status()
            return
        if self._backend_startup_in_flight:
            return

        self._backend_startup_in_flight = True
        dash = self.admin_window.pages.get("dashboard")
        if dash is not None and hasattr(dash, "lbl_health_msg"):
            dash.card_system.set_value("Đang tải", "Khởi tạo backend...")
            dash.lbl_health_msg.setText("Đang khởi tạo SQLite, Qdrant và mô hình AI...")

        self.admin_controller.startup_async(self._emit_backend_ready)

    def _emit_backend_ready(self, res) -> None:
        if self._shut_down:
            return
        try:
            self._backend_ready.emit(res)
        except RuntimeError:
            pass

    def _on_backend_ready(self, res) -> None:
        self._backend_startup_in_flight = False
        if self._shut_down:
            return
        if getattr(res, "ok", False) or self.admin_controller.is_initialized:
            self.admin_window.refresh_current_page()
            self.kiosk_controller.refresh_backend_status()
            if self.current_mode == "kiosk":
                self.kiosk_window.start_when_visible()
        else:
            msg = getattr(res, "message", None) or "Không thể khởi tạo backend."
            dash = self.admin_window.pages.get("dashboard")
            if dash is not None and hasattr(dash, "lbl_health_msg"):
                dash.card_system.set_value("Lỗi", "Khởi tạo thất bại")
                dash.lbl_health_msg.setText(msg)
            self.kiosk_controller.refresh_backend_status(error_detail=msg)

    def request_admin(self) -> bool:
        """Chuyển sang Admin; hỏi mật khẩu mỗi lần khi có AdminAuthService."""
        if self.auth is not None:
            dialog = AdminAuthDialog(self.auth, parent=self)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                self.kiosk_window.start_when_visible()
                return False
        shown = self.show_mode("admin")
        self.admin_window.refresh_current_page()
        return shown

    def show_mode(self, mode: str) -> bool:
        target = (mode or "").strip().lower()
        if target == "admin":
            self.stack.setCurrentWidget(self.admin_window)
            return True
        if target == "kiosk":
            self.stack.setCurrentWidget(self.kiosk_window)
            return True
        return False

    @property
    def current_mode(self) -> str:
        return "kiosk" if self.stack.currentWidget() is self.kiosk_window else "admin"

    def shutdown(self) -> None:
        if self._shut_down:
            return
        self._shut_down = True
        self.kiosk_window.shutdown()
        self.resources.shutdown()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.shutdown()
        super().closeEvent(event)
