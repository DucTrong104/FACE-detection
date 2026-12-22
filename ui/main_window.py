"""Unified PySide6 MainWindow hosting Admin and Kiosk views over one ResourceContainer."""

from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QMainWindow, QStackedWidget

from application.controllers.admin_controller import AdminController
from application.controllers.kiosk_controller import KioskController
from application.resources.resource_container import ResourceContainer
from ui.admin.main_window import AdminWindow
from ui.kiosk.kiosk_window import KioskWindow


class MainWindow(QMainWindow):
    """Top-level application window sharing a single ResourceContainer."""

    def __init__(
        self,
        resources: ResourceContainer,
        initial_mode: str = "admin",
        parent=None,
    ):
        super().__init__(parent)
        self.resources = resources
        self._shut_down = False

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

        self.admin_window.switch_to_kiosk.connect(lambda: self.show_mode("kiosk"))
        self.kiosk_window.switch_to_admin.connect(lambda: self.show_mode("admin"))

        self.show_mode(initial_mode)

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
