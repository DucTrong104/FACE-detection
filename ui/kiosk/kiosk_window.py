"""Attendance Kiosk skeleton window."""

from datetime import datetime

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from application.controllers.kiosk_controller import KioskController
from ui.components.status_badge import StatusBadge
from ui.theme.fonts import get_metric_font


class KioskWindow(QWidget):
    """Attendance Kiosk view with camera placeholder, recognition status, result, and clock."""

    switch_to_admin = Signal()

    def __init__(self, controller: KioskController, parent=None):
        super().__init__(parent)
        self.controller = controller

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(16)

        header = QHBoxLayout()
        title = QLabel("Chấm công Khuôn mặt")
        title.setObjectName("HeadingLabel")
        header.addWidget(title)

        header.addStretch(1)

        self.clock_label = QLabel()
        self.clock_label.setFont(get_metric_font(14))
        header.addWidget(self.clock_label)

        self.admin_btn = QPushButton("Chế độ Quản trị")
        self.admin_btn.clicked.connect(self.switch_to_admin.emit)
        header.addWidget(self.admin_btn)
        layout.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(16)

        self.camera_placeholder = QFrame()
        self.camera_placeholder.setObjectName("SurfaceCard")
        cam_layout = QVBoxLayout(self.camera_placeholder)
        cam_label = QLabel("Khung hiển thị Camera\n(Quản lý qua CameraWorker ở Phase 3)")
        cam_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cam_label.setObjectName("MutedLabel")
        cam_layout.addWidget(cam_label)
        body.addWidget(self.camera_placeholder, 3)

        side = QFrame()
        side.setObjectName("SurfaceCard")
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(18, 18, 18, 18)
        side_layout.setSpacing(12)

        side_layout.addWidget(QLabel("Trạng thái nhận diện"))
        self.recognition_badge = StatusBadge("Đang chờ camera", level="info")
        side_layout.addWidget(self.recognition_badge)

        side_layout.addSpacing(8)
        side_layout.addWidget(QLabel("Thông tin nhân viên"))
        self.employee_label = QLabel("—")
        self.employee_label.setObjectName("MutedLabel")
        side_layout.addWidget(self.employee_label)

        side_layout.addSpacing(8)
        side_layout.addWidget(QLabel("Kết quả chấm công"))
        self.result_badge = StatusBadge("Chưa có dữ liệu", level="neutral")
        side_layout.addWidget(self.result_badge)

        side_layout.addStretch(1)
        body.addWidget(side, 1)

        layout.addLayout(body, 1)

        self._clock_timer = QTimer(self)
        self._clock_timer.timeout.connect(self._update_clock)
        self._clock_timer.start(1000)
        self._update_clock()

    def _update_clock(self) -> None:
        self.clock_label.setText(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    def shutdown(self) -> None:
        if self._clock_timer.isActive():
            self._clock_timer.stop()
