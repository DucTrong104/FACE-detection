"""Khung quét khuôn mặt: camera nằm trong hình tròn, quanh viền là vòng vạch sáng dần theo hướng quay đầu."""

import math
import time
from typing import List, Optional, Tuple

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QTransform
from PySide6.QtWidgets import QSizePolicy, QWidget

from application.workers.kiosk_models import CameraFramePayload
from ui.theme.palette import KIOSK_BAD, KIOSK_DISC, KIOSK_OK, KIOSK_WARN

# Góc trên màn hình (độ, ngược chiều kim đồng hồ). Ảnh hiển thị như soi gương nên
# bên trái của người dùng cũng nằm bên trái màn hình.
RIGHT, TOP, LEFT, BOTTOM = 0.0, 90.0, 180.0, 270.0

# (góc giữa, nửa độ rộng cung, mức đầy 0..1)
Arc = Tuple[float, float, float]
FULL_RING: Arc = (TOP, 180.0, 1.0)

TONE_COLORS = {"ok": KIOSK_OK, "warn": KIOSK_WARN, "bad": KIOSK_BAD}


def _angle_gap(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


class CameraViewportWidget(QWidget):
    """Vẽ khung hình camera trong hình tròn kèm vòng tiến độ. Không chứa logic nhận diện."""

    TICKS = 96
    MARGIN = 6.0
    TICK_IDLE = 9.0
    TICK_LIT = 20.0
    GAP = 14.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("CameraViewport")
        self.setMinimumSize(260, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._image: Optional[QImage] = None
        self._levels: List[float] = [0.0] * self.TICKS
        self._targets: List[float] = [0.0] * self.TICKS
        self._tone = "ok"
        self._hint: Optional[float] = None
        self._check = 0.0
        self._check_target = 0.0
        self._fill_light_active: bool = False
        self._last_tick = time.monotonic()

        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._animate)

    def set_fill_light_active(self, active: bool) -> None:
        """Toggle a pure-Qt bright surround halo around the circular scanner in low-light rooms."""
        flag = bool(active)
        if self._fill_light_active != flag:
            self._fill_light_active = flag
            self.update()

    # ---- Dữ liệu vào ----

    def update_frame(self, payload: CameraFramePayload) -> None:
        rgb = getattr(payload, "frame_rgb", None)
        if rgb is None or rgb.ndim != 3 or rgb.shape[2] < 3:
            return
        h, w = rgb.shape[:2]
        self._image = QImage(rgb.data, w, h, int(rgb.strides[0]), QImage.Format.Format_RGB888).copy()
        self.update()

    def clear_feed(self) -> None:
        self._image = None
        self.set_scan([])

    def set_scan(
        self,
        arcs: List[Arc],
        tone: str = "ok",
        hint: Optional[float] = None,
        success: bool = False,
    ) -> None:
        """
        arcs: các cung cần sáng. hint: hướng cần quay tới (vạch chạy gợi ý). success: hiện dấu hoàn tất.
        """
        for i in range(self.TICKS):
            angle = 360.0 * i / self.TICKS
            self._targets[i] = max(
                (1.0 for center, half, amount in arcs
                 if amount > 0.0 and _angle_gap(angle, center) <= half * min(1.0, amount) + 1e-6),
                default=0.0,
            )
        self._tone = tone
        self._hint = hint
        self._check_target = 1.0 if success else 0.0
        if not self._timer.isActive() and self._needs_animation():
            self._last_tick = time.monotonic()
            self._timer.start()
        self.update()

    @property
    def lit_fraction(self) -> float:
        return sum(self._targets) / self.TICKS

    # ---- Chuyển động ----

    def _needs_animation(self) -> bool:
        return (
            self._hint is not None
            or self._check != self._check_target
            or any(a != b for a, b in zip(self._levels, self._targets))
        )

    def _animate(self) -> None:
        now = time.monotonic()
        dt = min(0.1, now - self._last_tick)
        self._last_tick = now
        ease = 1.0 - math.exp(-dt * 11.0)
        for i, target in enumerate(self._targets):
            value = self._levels[i] + (target - self._levels[i]) * ease
            self._levels[i] = target if abs(target - value) < 0.01 else value
        step = dt / 0.35
        if self._check < self._check_target:
            self._check = min(self._check_target, self._check + step)
        elif self._check > self._check_target:
            self._check = max(self._check_target, self._check - step * 2.0)
        if not self._needs_animation():
            self._timer.stop()
        self.update()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(event)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self._needs_animation():
            self._last_tick = time.monotonic()
            self._timer.start()

    # ---- Vẽ ----

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        outer = min(self.width(), self.height()) / 2.0 - self.MARGIN
        center = QPointF(self.width() / 2.0, self.height() / 2.0)
        disc = outer - self.TICK_LIT - self.GAP
        if self._fill_light_active and outer > 24.0:
            # Soft warm-white ring-light halo around the circular face scanner
            painter.setPen(QPen(QColor("#FEF08A"), 10.0))
            painter.setBrush(QColor("#FFFBEB"))
            painter.drawEllipse(center, outer + 2.0, outer + 2.0)
        if disc > 20.0:
            self._paint_disc(painter, center, disc)
            self._paint_ticks(painter, center, disc + self.GAP)
            if self._check > 0.0:
                self._paint_check(painter, center, disc)
        painter.end()

    def _paint_disc(self, painter: QPainter, center: QPointF, radius: float) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(KIOSK_DISC))
        painter.drawEllipse(center, radius, radius)
        if self._image is None:
            return
        scale = 2.0 * radius / min(self._image.width(), self._image.height())
        transform = QTransform()
        transform.translate(center.x(), center.y())
        transform.scale(scale, scale)
        transform.translate(-self._image.width() / 2.0, -self._image.height() / 2.0)
        brush = QBrush(self._image)
        brush.setTransform(transform)
        painter.setBrush(brush)
        painter.drawEllipse(center, radius, radius)

    def _paint_ticks(self, painter: QPainter, center: QPointF, inner: float) -> None:
        lit = QColor(TONE_COLORS.get(self._tone, KIOSK_OK))
        phase = (time.monotonic() * 0.75) % 1.0
        for i, level in enumerate(self._levels):
            angle = 360.0 * i / self.TICKS
            glow = 0.0
            if self._hint is not None:
                # Vệt sáng trượt dọc hai phía của vòng, chụm lại ở hướng cần quay tới
                gap = _angle_gap(angle, self._hint)
                glow = max(0.0, 1.0 - abs(gap - 110.0 * (1.0 - phase)) / 24.0) * (1.0 - gap / 180.0)
            color = QColor(255, 255, 255, int(46 + 150 * glow))
            if level > 0.0:
                color = QColor(
                    int(color.red() + (lit.red() - color.red()) * level),
                    int(color.green() + (lit.green() - color.green()) * level),
                    int(color.blue() + (lit.blue() - color.blue()) * level),
                    int(color.alpha() + (255 - color.alpha()) * level),
                )
            length = self.TICK_IDLE + (self.TICK_LIT - self.TICK_IDLE) * max(level, glow * 0.6)
            rad = math.radians(angle)
            dx, dy = math.cos(rad), -math.sin(rad)
            painter.setPen(QPen(color, 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(
                QPointF(center.x() + dx * inner, center.y() + dy * inner),
                QPointF(center.x() + dx * (inner + length), center.y() + dy * (inner + length)),
            )

    def _paint_check(self, painter: QPainter, center: QPointF, radius: float) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(12, 15, 14, int(165 * self._check)))
        painter.drawEllipse(center, radius, radius)
        r = radius * 0.3
        path = QPainterPath(QPointF(center.x() - r, center.y() + r * 0.05))
        path.lineTo(center.x() - r * 0.28, center.y() + r * 0.72)
        path.lineTo(center.x() + r, center.y() - r * 0.7)
        length = path.length()
        pen = QPen(QColor(KIOSK_OK), max(6.0, radius * 0.055), Qt.PenStyle.SolidLine,
                   Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        drawn = max(0.001, length * self._check / pen.widthF())
        pen.setDashPattern([drawn, length / pen.widthF() + 10.0])
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(pen)
        painter.drawPath(path)
