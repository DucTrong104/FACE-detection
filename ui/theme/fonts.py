"""Typography helpers for OLPAI PySide6 UI."""

from PySide6.QtGui import QFont


def get_app_font() -> QFont:
    font = QFont("Segoe UI", 10)
    font.setStyleHint(QFont.StyleHint.SansSerif)
    return font


def get_heading_font(point_size: int = 16) -> QFont:
    font = QFont("Segoe UI", point_size)
    font.setWeight(QFont.Weight.DemiBold)
    return font


def get_metric_font(point_size: int = 22) -> QFont:
    font = QFont("Segoe UI", point_size)
    font.setWeight(QFont.Weight.Bold)
    return font
