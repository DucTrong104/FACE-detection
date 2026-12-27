"""Một con số kèm tên và ghi chú."""

from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout


class StatCard(QFrame):
    def __init__(self, title: str, value: str = "0", subtitle: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("StatCard")
        self.setMinimumWidth(150)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 16, 4)
        layout.setSpacing(0)
        self._title_label = QLabel(title)
        self._value_label = QLabel(value)
        self._value_label.setObjectName("FigureLabel")
        self._subtitle_label = QLabel(subtitle)
        self._subtitle_label.setObjectName("MutedLabel")
        for label in (self._title_label, self._value_label, self._subtitle_label):
            layout.addWidget(label)

    def set_value(self, value: str, subtitle: str = "") -> None:
        self._value_label.setText(value)
        if subtitle:
            self._subtitle_label.setText(subtitle)
