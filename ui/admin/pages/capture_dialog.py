"""Hộp thoại chụp ảnh khuôn mặt từ camera để đăng ký nhân viên."""

from typing import List

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from application.controllers.admin_controller import AdminController
from ui.components.dialogs import show_confirm
from ui.kiosk.lighting_notice import LightingNotice
from ui.kiosk.presentation import format_lighting
from ui.kiosk.camera_view import BOTTOM, LEFT, RIGHT, TOP, CameraViewportWidget

# Mỗi ảnh chụp được làm sáng một phần tư vòng, theo đúng thứ tự thẳng, thẳng, trái, phải
_CAPTURE_ARCS = (TOP, BOTTOM, LEFT, RIGHT)
_CAPTURE_HINTS = {2: LEFT, 3: RIGHT}


class CaptureDialog(QDialog):
    """Hiện camera, hướng dẫn quay đầu và tự chụp. Kết quả nằm ở `images`."""

    _frame = Signal(object)
    _progress = Signal(object)
    _error = Signal(str)

    def __init__(self, controller: AdminController, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.images: List[np.ndarray] = []
        self._worker = None

        self.setWindowTitle("Đăng ký khuôn mặt")
        self.setObjectName("Kiosk")
        root = QVBoxLayout(self)
        root.setContentsMargins(40, 28, 40, 24)
        root.setSpacing(12)

        self.lbl_lighting = LightingNotice()
        self.lbl_lighting.setWordWrap(True)
        self.lbl_lighting.setMinimumHeight(56)
        self.lbl_lighting.setFixedWidth(480)
        root.addWidget(self.lbl_lighting, 0, Qt.AlignmentFlag.AlignHCenter)

        self.scan = CameraViewportWidget()
        self.scan.setFixedSize(480, 480)
        root.addWidget(self.scan, 0, Qt.AlignmentFlag.AlignHCenter)

        self.lbl_hint = QLabel("Đang mở camera")
        self.lbl_hint.setObjectName("KioskHeadline")
        self.lbl_hint.setStyleSheet("font-size: 24px;")
        self.lbl_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_hint.setWordWrap(True)
        self.lbl_hint.setMinimumHeight(64)
        root.addWidget(self.lbl_hint)

        row = QHBoxLayout()
        row.addStretch(1)
        btn_cancel = QPushButton("Hủy")
        btn_cancel.clicked.connect(self.reject)
        row.addWidget(btn_cancel)
        root.addLayout(row)

        self._frame.connect(self._show_frame)
        self._progress.connect(self._show_progress)
        self._error.connect(self._show_error)

    def exec(self) -> int:
        self._worker = self.controller.create_enrollment_worker(
            self._frame.emit, self._progress.emit, self._error.emit
        )
        self._worker.start()
        return super().exec()

    def done(self, result: int) -> None:
        self._stop_worker()
        super().done(result)

    def _stop_worker(self) -> None:
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.stop()
            self.images = list(worker.images)

    def _show_frame(self, payload) -> None:
        if self._worker is not None:
            self.scan.update_frame(payload)

    def _show_error(self, message: str) -> None:
        self.lbl_hint.setText(f"Lỗi camera: {message}")

    def _show_progress(self, progress) -> None:
        if self._worker is None:
            return
        self.scan.set_scan(
            [(angle, 45.0, 1.0) for angle in _CAPTURE_ARCS[:progress.captured]],
            hint=_CAPTURE_HINTS.get(progress.captured),
            success=progress.done,
        )
        self.lbl_hint.setText(progress.message)
        self.lbl_lighting.show_message(format_lighting(progress.lighting))
        if not progress.done:
            return
        self._stop_worker()
        if progress.mirror_suspected and show_confirm(
            self,
            "Kiểm tra hướng camera",
            "Camera ghi nhận hướng quay đầu tiên là bên PHẢI, trong khi ứng dụng yêu cầu bên TRÁI.\n\n"
            "Lúc đó bạn có thật sự quay sang TRÁI của mình không?\n\n"
            "Chọn Yes nếu có: ứng dụng sẽ sửa lại hướng trái/phải cho camera này.\n"
            "Chọn No nếu bạn quay nhầm.",
        ):
            self.images = self.controller.toggle_camera_mirrored(self.images)
        self.accept()
