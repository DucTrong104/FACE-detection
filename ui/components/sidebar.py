"""Sidebar navigation widget."""

from typing import Dict, List, Tuple

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFrame, QLabel, QPushButton, QVBoxLayout


class Sidebar(QFrame):
    """Vertical navigation sidebar emitting route keys on button click."""

    route_selected = Signal(str)

    def __init__(self, items: List[Tuple[str, str]], title: str = "Hệ thống", parent=None):
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self.setFixedWidth(220)
        self._buttons: Dict[str, QPushButton] = {}
        self._active_route: str = ""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 18, 14, 18)
        layout.setSpacing(6)

        brand = QLabel(title)
        brand.setObjectName("HeadingLabel")
        layout.addWidget(brand)

        sub = QLabel("Chấm công khuôn mặt")
        sub.setObjectName("MutedLabel")
        layout.addWidget(sub)
        layout.addSpacing(12)

        for route_key, label in items:
            btn = QPushButton(label)
            btn.setProperty("navButton", True)
            btn.setProperty("navActive", False)
            btn.clicked.connect(lambda _checked=False, k=route_key: self._on_click(k))
            layout.addWidget(btn)
            self._buttons[route_key] = btn

        layout.addStretch(1)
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

    @property
    def active_route(self) -> str:
        return self._active_route
