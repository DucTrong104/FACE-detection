"""Thanh điều hướng bên trái của khu quản trị."""

from typing import Dict, List, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QLabel, QPushButton, QVBoxLayout


class Sidebar(QFrame):
    """Danh sách trang và nút mở màn hình chấm công."""

    route_selected = Signal(str)
    switch_mode_requested = Signal()

    def __init__(self, items: List[Tuple[str, str]], title: str = "Hệ thống", parent=None):
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self.setFixedWidth(228)
        self._buttons: Dict[str, QPushButton] = {}
        self._active_route: str = ""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 30, 16, 24)
        layout.setSpacing(4)

        brand = QLabel(title)
        brand.setObjectName("SectionLabel")
        brand.setContentsMargins(14, 0, 0, 0)
        layout.addWidget(brand)
        layout.addSpacing(22)

        for route_key, label in items:
            btn = QPushButton(label)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setProperty("navButton", True)
            btn.setProperty("navActive", False)
            btn.clicked.connect(lambda _checked=False, k=route_key: self._on_click(k))
            layout.addWidget(btn)
            self._buttons[route_key] = btn

        layout.addStretch(1)
        self.btn_kiosk = QPushButton("Mở chấm công")
        self.btn_kiosk.setProperty("variant", "primary")
        self.btn_kiosk.clicked.connect(self.switch_mode_requested.emit)
        layout.addWidget(self.btn_kiosk)
        if items:
            self.set_active_route(items[0][0])

    def _on_click(self, route_key: str) -> None:
        self.set_active_route(route_key)
        self.route_selected.emit(route_key)

    def set_active_route(self, route_key: str) -> None:
        self._active_route = route_key
        for key, btn in self._buttons.items():
            btn.setProperty("navActive", key == route_key)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def set_label(self, route_key: str, label: str) -> None:
        if route_key in self._buttons:
            self._buttons[route_key].setText(label)

    @property
    def active_route(self) -> str:
        return self._active_route
