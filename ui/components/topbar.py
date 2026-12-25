"""Top header bar with page title and mode switcher."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton

from ui.components.status_badge import StatusBadge


class Topbar(QFrame):
    """Top bar displaying current page title, status badge, and mode switch."""

    switch_mode_requested = Signal()

    def __init__(self, title: str = "Tổng quan", parent=None):
        super().__init__(parent)
        self.setObjectName("Topbar")
        self.setFixedHeight(56)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(20, 8, 20, 8)
        layout.setSpacing(12)

        self._title_label = QLabel(title)
        self._title_label.setObjectName("HeadingLabel")
        layout.addWidget(self._title_label)

        layout.addStretch(1)

        self.status_badge = StatusBadge("Sẵn sàng", level="info")
        layout.addWidget(self.status_badge)

        self._switch_btn = QPushButton("Chế độ Kiosk")
        self._switch_btn.setProperty("variant", "primary")
        self._switch_btn.clicked.connect(self.switch_mode_requested.emit)
        layout.addWidget(self._switch_btn)

    def set_title(self, title: str) -> None:
        self._title_label.setText(title)

    def set_switch_label(self, label: str) -> None:
        self._switch_btn.setText(label)
