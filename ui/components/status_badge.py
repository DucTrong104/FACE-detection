"""Status badge pill widget."""

from PySide6.QtWidgets import QLabel

_LEVEL_STYLES = {
    "success": ("#064E3B", "#34D399", "#10B981"),
    "warning": ("#78350F", "#FBBF24", "#F59E0B"),
    "danger": ("#7F1D1D", "#FCA5A5", "#EF4444"),
    "info": ("#0C4A6E", "#7DD3FC", "#38BDF8"),
    "neutral": ("#1E293B", "#CBD5E1", "#475569"),
}


class StatusBadge(QLabel):
    """Compact colored status indicator pill."""

    def __init__(self, text: str = "", level: str = "neutral", parent=None):
        super().__init__(text, parent)
        self.set_status(text, level)

    def set_status(self, text: str, level: str = "neutral") -> None:
        self.setText(text)
        bg, fg, border = _LEVEL_STYLES.get(level, _LEVEL_STYLES["neutral"])
        self.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 1px solid {border}; "
            f"border-radius: 10px; padding: 3px 10px; font-size: 12px; font-weight: 600;"
        )
