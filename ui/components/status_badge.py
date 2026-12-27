"""Dòng trạng thái ngắn, phân biệt mức độ bằng màu chữ."""

from PySide6.QtWidgets import QLabel

from ui.theme.palette import ACCENT, DANGER, MUTED, WARNING

_LEVEL_COLORS = {"success": ACCENT, "warning": WARNING, "danger": DANGER, "info": MUTED, "neutral": MUTED}


class StatusBadge(QLabel):
    def __init__(self, text: str = "", level: str = "neutral", parent=None):
        super().__init__(text, parent)
        self.set_status(text, level)

    def set_status(self, text: str, level: str = "neutral") -> None:
        self.setText(text)
        color = _LEVEL_COLORS.get(level, MUTED)
        self.setStyleSheet(f"color: {color}; background: transparent; font-weight: 500;")
