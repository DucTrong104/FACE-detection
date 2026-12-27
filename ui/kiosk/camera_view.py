"""Live camera viewport widget with native PySide6 QPainter Priority Zone & face overlays.

Renders RGB frames and crisp Vietnamese Unicode labels without importing OpenCV (`cv2`),
SQLite, Qdrant, or `core.pipeline`.
"""

from typing import List, Optional, Tuple

from PySide6.QtCore import QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from application.workers.kiosk_models import (
    CameraFramePayload,
    CameraState,
    KioskFaceItem,
    PriorityZoneState,
    compute_priority_zone_rect,
)
from ui.kiosk.presentation import (
    FACE_STATUS_COLORS,
    PRIORITY_ZONE_COLOR,
    SELECTED_FACE_COLOR,
    format_camera_status,
    format_face_label,
)


class CameraViewportWidget(QWidget):
    """Non-blocking live camera feed renderer with Priority Zone (40% x 55%) and face boxes."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("CameraViewport")
        self.setMinimumSize(480, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._image: Optional[QImage] = None
        self._frame_w: int = 0
        self._frame_h: int = 0
        self._faces: List[KioskFaceItem] = []
        self._priority_zone: Optional[PriorityZoneState] = None
        self._camera_state: CameraState = CameraState.STOPPED
        self._fps: float = 0.0
        self._fill_light_active: bool = False

    def set_fill_light_active(self, active: bool) -> None:
        """Toggle a pure-Qt bright surround border to gently illuminate the user's face in dim rooms."""
        flag = bool(active)
        if self._fill_light_active != flag:
            self._fill_light_active = flag
            self.update()

    def update_frame(self, payload: CameraFramePayload) -> None:
        """Accept a display-ready RGB frame payload and schedule an asynchronous repaint."""
        if payload is None or payload.frame_rgb is None or payload.frame_w <= 0 or payload.frame_h <= 0:
            return
        rgb = payload.frame_rgb
        if rgb.ndim == 3 and rgb.shape[2] >= 3:
            h, w = rgb.shape[:2]
            bytes_per_line = int(rgb.strides[0])
            qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
        elif rgb.ndim == 2:
            h, w = rgb.shape[:2]
            bytes_per_line = int(rgb.strides[0])
            qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_Grayscale8).copy()
        else:
            return

        self._image = qimg
        self._frame_w = payload.frame_w
        self._frame_h = payload.frame_h
        self.update()

    def update_overlay(
        self,
        faces: List[KioskFaceItem],
        priority_zone: Optional[PriorityZoneState],
        camera_state: CameraState,
        fps: float = 0.0,
    ) -> None:
        self._faces = list(faces)
        self._priority_zone = priority_zone
        self._camera_state = camera_state
        self._fps = float(fps)
        self.update()

    def clear_feed(self) -> None:
        self._image = None
        self._frame_w = 0
        self._frame_h = 0
        self._faces = []
        self._priority_zone = None
        self.update()

    def _compute_draw_rect(self) -> QRect:
        if self._image is None or self._frame_w <= 0 or self._frame_h <= 0:
            return self.rect()
        widget_w = max(1, self.width())
        widget_h = max(1, self.height())
        scale = min(widget_w / float(self._frame_w), widget_h / float(self._frame_h))
        draw_w = max(1, int(round(self._frame_w * scale)))
        draw_h = max(1, int(round(self._frame_h * scale)))
        x = (widget_w - draw_w) // 2
        y = (widget_h - draw_h) // 2
        return QRect(x, y, draw_w, draw_h)

    @staticmethod
    def _map_rect(
        bbox: Tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
        target: QRect,
    ) -> QRectF:
        if frame_w <= 0 or frame_h <= 0:
            return QRectF()
        sx = target.width() / float(frame_w)
        sy = target.height() / float(frame_h)
        x1 = target.x() + bbox[0] * sx
        y1 = target.y() + bbox[1] * sy
        x2 = target.x() + bbox[2] * sx
        y2 = target.y() + bbox[3] * sy
        return QRectF(x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1))

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        # Surface background (warm-white fill-light halo when active in low-light rooms)
        if self._fill_light_active:
            painter.fillRect(self.rect(), QColor("#FFFBEB"))
            border_pen = QPen(QColor("#FEF08A"), 6.0)
            painter.setPen(border_pen)
            painter.drawRoundedRect(self.rect().adjusted(3, 3, -3, -3), 10, 10)
        else:
            painter.fillRect(self.rect(), QColor("#0F172A"))
            border_pen = QPen(QColor("#334155"), 1.5)
            painter.setPen(border_pen)
            painter.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 10, 10)

        if self._image is None:
            self._paint_placeholder(painter)
            painter.end()
            return

        target = self._compute_draw_rect()
        if self._fill_light_active and target.width() > 48 and target.height() > 48:
            # Soft inner luminous margin around the camera image acts as screen ring-light
            target = target.adjusted(14, 14, -14, -14)
        painter.drawImage(target, self._image)

        self._paint_priority_zone(painter, target)
        self._paint_faces(painter, target)
        self._paint_hud(painter, target)
        painter.end()

    def _paint_placeholder(self, painter: QPainter) -> None:
        status_text, _level = format_camera_status(self._camera_state)
        title_font = QFont("Segoe UI", 14, QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.setPen(QColor("#CBD5E1"))
        painter.drawText(
            self.rect().adjusted(24, -18, -24, -18),
            Qt.AlignmentFlag.AlignCenter,
            status_text,
        )

        hint_font = QFont("Segoe UI", 10)
        painter.setFont(hint_font)
        painter.setPen(QColor("#64748B"))
        painter.drawText(
            self.rect().adjusted(24, 24, -24, 24),
            Qt.AlignmentFlag.AlignCenter,
            "Khung hình camera trực tiếp • Vùng ưu tiên 40% × 55%",
        )

    def _paint_priority_zone(self, painter: QPainter, target: QRect) -> None:
        if self._priority_zone is not None and self._priority_zone.zone.frame_w > 0:
            zone = self._priority_zone.zone.mirrored()
            fw, fh = zone.frame_w, zone.frame_h
        else:
            zone = compute_priority_zone_rect(self._frame_w, self._frame_h)
            fw, fh = self._frame_w, self._frame_h

        rect = self._map_rect(zone.as_tuple(), fw, fh, target)
        if rect.isEmpty():
            return

        has_selected = bool(
            self._priority_zone is not None and self._priority_zone.selected_employee_id
        )
        zone_color = QColor(SELECTED_FACE_COLOR if has_selected else PRIORITY_ZONE_COLOR)

        fill_color = QColor(zone_color)
        fill_color.setAlpha(28 if has_selected else 18)
        painter.fillRect(rect, fill_color)

        dash_pen = QPen(zone_color, 2.0, Qt.PenStyle.DashLine)
        painter.setPen(dash_pen)
        painter.drawRect(rect)

        # Corner accent brackets
        corner_len = min(22.0, rect.width() * 0.15, rect.height() * 0.15)
        solid_pen = QPen(zone_color, 3.0)
        painter.setPen(solid_pen)
        x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
        painter.drawLine(int(x1), int(y1), int(x1 + corner_len), int(y1))
        painter.drawLine(int(x1), int(y1), int(x1), int(y1 + corner_len))
        painter.drawLine(int(x2), int(y1), int(x2 - corner_len), int(y1))
        painter.drawLine(int(x2), int(y1), int(x2), int(y1 + corner_len))
        painter.drawLine(int(x1), int(y2), int(x1 + corner_len), int(y2))
        painter.drawLine(int(x1), int(y2), int(x1), int(y2 - corner_len))
        painter.drawLine(int(x2), int(y2), int(x2 - corner_len), int(y2))
        painter.drawLine(int(x2), int(y2), int(x2), int(y2 - corner_len))

        # Label pill above Priority Zone
        label = "Vùng ưu tiên (40% × 55%)"
        font = QFont("Segoe UI", 9, QFont.Weight.DemiBold)
        painter.setFont(font)
        fm = QFontMetrics(font)
        tw = fm.horizontalAdvance(label) + 14
        th = fm.height() + 6
        pill_x = rect.center().x() - tw / 2.0
        pill_y = max(float(target.top()) + 4.0, rect.top() - th - 6.0)
        pill_rect = QRectF(pill_x, pill_y, tw, th)
        painter.fillRect(pill_rect, QColor(15, 23, 42, 200))
        painter.setPen(zone_color)
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, label)

    def _paint_faces(self, painter: QPainter, target: QRect) -> None:
        if not self._faces or self._frame_w <= 0 or self._frame_h <= 0:
            return

        label_font = QFont("Segoe UI", 10, QFont.Weight.DemiBold)
        painter.setFont(label_font)
        fm = QFontMetrics(label_font)

        for face in self._faces:
            rect = self._map_rect(face.display_bbox, self._frame_w, self._frame_h, target)
            if rect.isEmpty():
                continue

            hex_color = (
                SELECTED_FACE_COLOR
                if face.is_selected
                else FACE_STATUS_COLORS.get(face.status, "#94A3B8")
            )
            color = QColor(hex_color)
            pen_width = 3.5 if face.is_selected else 2.0
            painter.setPen(QPen(color, pen_width))
            painter.drawRoundedRect(rect, 4, 4)

            label = format_face_label(face)
            tw = fm.horizontalAdvance(label) + 14
            th = fm.height() + 8
            lx = max(float(target.left()) + 2.0, min(rect.left(), float(target.right()) - tw - 2.0))
            ly = rect.top() - th - 4.0
            if ly < float(target.top()) + 2.0:
                ly = min(rect.bottom() + 4.0, float(target.bottom()) - th - 2.0)

            bg_rect = QRectF(lx, ly, tw, th)
            painter.fillRect(bg_rect, QColor(11, 17, 32, 215))
            painter.setPen(QPen(color, 1.0))
            painter.drawRect(bg_rect)
            painter.setPen(QColor("#F8FAFC"))
            painter.drawText(bg_rect, Qt.AlignmentFlag.AlignCenter, label)

    def _paint_hud(self, painter: QPainter, target: QRect) -> None:
        if self._fps <= 0.0:
            return
        hud_text = f"AI {self._fps:.1f} FPS"
        font = QFont("Segoe UI", 9, QFont.Weight.Medium)
        painter.setFont(font)
        fm = QFontMetrics(font)
        tw = fm.horizontalAdvance(hud_text) + 14
        th = fm.height() + 6
        hud_rect = QRectF(target.right() - tw - 10, target.top() + 10, tw, th)
        painter.fillRect(hud_rect, QColor(11, 17, 32, 185))
        painter.setPen(QColor("#CBD5E1"))
        painter.drawText(hud_rect, Qt.AlignmentFlag.AlignCenter, hud_text)
