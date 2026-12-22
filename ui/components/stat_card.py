"""KPI summary card component."""

from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout

from ui.theme.fonts import get_metric_font


class StatCard(QFrame):
    """Reusable summary metric card."""

    def __init__(self, title: str, value: str = "0", subtitle: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("StatCard")
        self.setMinimumWidth(160)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(4)

        self._title_label = QLabel(title)
        self._title_label.setObjectName("MutedLabel")
        layout.addWidget(self._title_label)

        self._value_label = QLabel(value)
        self._value_label.setFont(get_metric_font())
        self._value_label.setStyleSheet("background-color: transparent;")
        layout.addWidget(self._value_label)

        self._subtitle_label = QLabel(subtitle)
        self._subtitle_label.setObjectName("MutedLabel")
        layout.addWidget(self._subtitle_label)

    def set_value(self, value: str, subtitle: str = "") -> None:
        self._value_label.setText(value)
        if subtitle:
            self._subtitle_label.setText(subtitle)
