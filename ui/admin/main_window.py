"""Admin module container widget with sidebar routing."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QStackedWidget, QVBoxLayout, QWidget

from application.controllers.admin_controller import AdminController
from ui.admin.pages.placeholders import ADMIN_ROUTES, create_admin_pages
from ui.components.sidebar import Sidebar
from ui.components.topbar import Topbar


class AdminWindow(QWidget):
    """Admin workspace hosting sidebar navigation, topbar, and page stack."""

    switch_to_kiosk = Signal()

    def __init__(self, controller: AdminController, parent=None):
        super().__init__(parent)
        self.controller = controller
        self._route_titles = dict(ADMIN_ROUTES)

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.sidebar = Sidebar(ADMIN_ROUTES, title="Quản trị")
        root.addWidget(self.sidebar)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        self.topbar = Topbar("Tổng quan")
        self.topbar.set_switch_label("Chuyển sang Kiosk")
        self.topbar.switch_mode_requested.connect(self.switch_to_kiosk.emit)
        right_layout.addWidget(self.topbar)

        self.stack = QStackedWidget()
        self.pages = create_admin_pages(controller)
        for key, _label in ADMIN_ROUTES:
            self.stack.addWidget(self.pages[key])
        right_layout.addWidget(self.stack, 1)
        self.pages["employees"].open_kiosk.connect(self.switch_to_kiosk.emit)

        root.addWidget(right, 1)

        self.sidebar.route_selected.connect(self.navigate_to)
        self.navigate_to("dashboard")

    def navigate_to(self, route_key: str) -> bool:
        page = self.pages.get(route_key)
        if page is None:
            return False
        self.stack.setCurrentWidget(page)
        self.sidebar.set_active_route(route_key)
        self.topbar.set_title(self._route_titles.get(route_key, route_key.title()))
        if self.controller.is_initialized and hasattr(page, "refresh_data"):
            page.refresh_data()
        return True

    def refresh_current_page(self) -> None:
        page = self.stack.currentWidget()
        if page is not None and self.controller.is_initialized and hasattr(page, "refresh_data"):
            page.refresh_data()

    @property
    def current_route(self) -> str:
        widget = self.stack.currentWidget()
        return getattr(widget, "route_key", "")
