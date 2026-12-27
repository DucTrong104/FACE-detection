"""Dòng thời gian trong ngày: mỗi người một hàng, thanh màu là khoảng thời gian có mặt."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ui.theme.fonts import app_font
from ui.theme.palette import ACCENT, DANGER, INK, LINE, MUTED

# (phút bắt đầu, phút kết thúc hoặc None nếu chưa ra), tính từ 0 giờ
Span = Tuple[int, Optional[int]]


@dataclass
class DayRow:
    employee_id: str
    full_name: str
    spans: List[Span] = field(default_factory=list)

    @property
    def is_working(self) -> bool:
        return any(end is None for _start, end in self.spans)


def clock_text(minutes: int) -> str:
    minutes %= 24 * 60
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def axis_range(rows: List[DayRow], now: Optional[int]) -> Tuple[int, int]:
    """Khung giờ hiển thị theo giờ tròn: ít nhất 7 đến 18 giờ, nới ra nếu có người đến sớm hoặc về muộn."""
    points = [m for r in rows for span in r.spans for m in span if m is not None]
    if now is not None:
        points.append(now)
    first = min([7 * 60, *points]) // 60 * 60
    last = -(-max([18 * 60, *points]) // 60) * 60
    return first, max(last, first + 60)


class DayTimeline(QWidget):
    ROW_H = 52
    HEAD_H = 34
    NAME_W = 210
    STATUS_W = 170

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows: List[DayRow] = []
        self.now: Optional[int] = None
        self.setMinimumWidth(620)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.set_rows([], None)

    def set_rows(self, rows: List[DayRow], now: Optional[int]) -> None:
        self.rows = rows
        self.now = now
        self.setFixedHeight(self.HEAD_H + max(1, len(rows)) * self.ROW_H + 8)
        self.setAccessibleName("Giờ có mặt hôm nay")
        self.setAccessibleDescription("; ".join(f"{r.full_name}: {self.status_text(r)[0]}" for r in rows))
        self.update()

    @staticmethod
    def status_text(row: DayRow) -> Tuple[str, str]:
        if not row.spans:
            return "Chưa vào", MUTED
        if row.is_working:
            return f"Vào {clock_text(row.spans[-1][0])}, đang làm", ACCENT
        return f"{clock_text(row.spans[0][0])} đến {clock_text(row.spans[-1][1])}", INK

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        left = float(self.NAME_W)
        right = float(self.width() - self.STATUS_W - 24)
        first, last = axis_range(self.rows, self.now)
        bottom = self.HEAD_H + len(self.rows) * self.ROW_H

        def x_of(minute: float) -> float:
            return left + (right - left) * (minute - first) / (last - first)

        small = app_font(12)
        painter.setFont(small)
        step = 60 * (1 if right - left > 70 * (last - first) / 60 else 2 if last - first <= 14 * 60 else 3)
        for minute in range(first, last + 1, step):
            x = x_of(minute)
            painter.setPen(QPen(QColor(LINE), 1.0))
            painter.drawLine(QPointF(x, self.HEAD_H - 4), QPointF(x, bottom))
            painter.setPen(QColor(MUTED))
            painter.drawText(QRectF(x - 24, 4, 48, 20), Qt.AlignmentFlag.AlignCenter, f"{minute // 60} giờ"[:7])

        name_font = app_font(14, QFont.Weight.Medium)
        for i, row in enumerate(self.rows):
            top = self.HEAD_H + i * self.ROW_H
            mid = top + self.ROW_H / 2.0
            painter.setFont(name_font)
            painter.setPen(QColor(INK if row.spans else MUTED))
            name = QFontMetrics(name_font).elidedText(
                row.full_name or row.employee_id, Qt.TextElideMode.ElideRight, self.NAME_W - 24
            )
            painter.drawText(QRectF(0, mid - 20, self.NAME_W, 22), Qt.AlignmentFlag.AlignVCenter, name)
            painter.setFont(small)
            painter.setPen(QColor(MUTED))
            painter.drawText(QRectF(0, mid + 1, self.NAME_W, 18), Qt.AlignmentFlag.AlignVCenter, row.employee_id)

            painter.setPen(Qt.PenStyle.NoPen)
            for start, end in row.spans:
                stop = end if end is not None else (self.now if self.now is not None else last)
                color = QColor(ACCENT)
                if end is not None:
                    color.setAlpha(105)
                painter.setBrush(color)
                x1 = x_of(start)
                width = max(6.0, x_of(max(stop, start)) - x1)
                painter.drawRoundedRect(QRectF(x1, mid - 8, width, 16), 5, 5)

            text, tone = self.status_text(row)
            painter.setFont(app_font(13))
            painter.setPen(QColor(tone))
            painter.drawText(QRectF(right + 24, mid - 12, self.STATUS_W, 24), Qt.AlignmentFlag.AlignVCenter, text)

        if self.now is not None and self.rows:
            x = x_of(self.now)
            painter.setPen(QPen(QColor(DANGER), 1.5))
            painter.drawLine(QPointF(x, self.HEAD_H - 4), QPointF(x, bottom))
        painter.end()
