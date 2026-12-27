"""Hộp thoại chụp ảnh khuôn mặt từ camera để đăng ký nhân viên."""

from typing import List, Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout

from application.controllers.admin_controller import AdminController
from ui.components.dialogs import show_confirm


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

        self.setWindowTitle("Chụp ảnh từ camera")
        root = QVBoxLayout(self)
        root.setSpacing(12)

        self.lbl_video = QLabel("Đang mở camera...")
        self.lbl_video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_video.setFixedSize(720, 405)
        root.addWidget(self.lbl_video)

        self.lbl_hint = QLabel("Nhìn thẳng vào camera")
        self.lbl_hint.setObjectName("HeadingLabel")
        self.lbl_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self.lbl_hint)

        self.bar = QProgressBar()
        self.bar.setRange(0, 4)
        self.bar.setFormat("Đã chụp %v/%m")
        root.addWidget(self.bar)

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
        rgb: Optional[np.ndarray] = payload.frame_rgb
        if rgb is None or self._worker is None:
            return
        h, w = rgb.shape[:2]
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        self.lbl_video.setPixmap(QPixmap.fromImage(image).scaled(
            self.lbl_video.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        ))

    def _show_error(self, message: str) -> None:
        self.lbl_hint.setText(f"Lỗi camera: {message}")

    def _show_progress(self, progress) -> None:
        if self._worker is None:
            return
        self.bar.setMaximum(progress.total)
        self.bar.setValue(progress.captured)
        self.lbl_hint.setText(progress.message)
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
