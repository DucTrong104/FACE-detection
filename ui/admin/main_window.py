"""Admin module container widget with sidebar routing."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QStackedWidget, QWidget

from application.controllers.admin_controller import AdminController
from ui.admin.pages.placeholders import ADMIN_ROUTES, create_admin_pages
from ui.components.sidebar import Sidebar


class AdminWindow(QWidget):
    """Admin workspace hosting sidebar navigation and page stack."""

    switch_to_kiosk = Signal()

    def __init__(self, controller: AdminController, parent=None):
        super().__init__(parent)
        self.controller = controller

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.sidebar = Sidebar(ADMIN_ROUTES, title="Chấm công khuôn mặt")
        self.sidebar.switch_mode_requested.connect(self.switch_to_kiosk.emit)
        root.addWidget(self.sidebar)

        self.stack = QStackedWidget()
        self.pages = create_admin_pages(controller)
        for key, _label in ADMIN_ROUTES:
            self.stack.addWidget(self.pages[key])
        self.pages["employees"].open_kiosk.connect(self.switch_to_kiosk.emit)
        self.pages["alerts"].alerts_changed.connect(self._update_alert_count)
        root.addWidget(self.stack, 1)

        self.sidebar.route_selected.connect(self.navigate_to)
        self.navigate_to("dashboard")

    def navigate_to(self, route_key: str) -> bool:
        page = self.pages.get(route_key)
        if page is None:
            return False
        self.stack.setCurrentWidget(page)
        self.sidebar.set_active_route(route_key)
        if self.controller.is_initialized and hasattr(page, "refresh_data"):
            page.refresh_data()
            self._update_alert_count()
        return True

    def _update_alert_count(self) -> None:
        count = self.controller.count_unseen_alerts()
        self.sidebar.set_label("alerts", f"Cảnh báo ({count})" if count else "Cảnh báo")

    def refresh_current_page(self) -> None:
        page = self.stack.currentWidget()
        if page is not None and self.controller.is_initialized and hasattr(page, "refresh_data"):
            page.refresh_data()
            self._update_alert_count()

    @property
    def current_route(self) -> str:
        widget = self.stack.currentWidget()
        return getattr(widget, "route_key", "")
