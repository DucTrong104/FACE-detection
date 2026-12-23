"""Admin Recognition status & pipeline config page (Phase 2)."""

from PySide6.QtWidgets import (
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from application.controllers.admin_controller import AdminController
from ui.components.status_badge import StatusBadge


class RecognitionPage(QWidget):
    """Trang kiểm tra trạng thái pipeline nhận diện và thông số model."""

    route_key = "recognition"

    def __init__(self, controller: AdminController, parent=None):
        super().__init__(parent)
        self.controller = controller

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        header_row = QHBoxLayout()
        box = QVBoxLayout()
        title = QLabel("Nhận diện & Pipeline AI")
        title.setObjectName("HeadingLabel")
        desc = QLabel("Trạng thái detector SCRFD, recognizer ArcFace, Qdrant vector DB và cấu hình ngưỡng.")
        desc.setObjectName("MutedLabel")
        box.addWidget(title)
        box.addWidget(desc)
        header_row.addLayout(box, 1)

        self.btn_check = QPushButton("↻ Kiểm tra trạng thái")
        self.btn_check.setProperty("variant", "primary")
        self.btn_check.clicked.connect(self.refresh_data)
        header_row.addWidget(self.btn_check)
        layout.addLayout(header_row)

        # Status badges card
        status_card = QFrame()
        status_card.setObjectName("SurfaceCard")
        sl = QHBoxLayout(status_card)
        sl.setContentsMargins(16, 14, 16, 14)
        self.badge_init = StatusBadge("Hệ thống: Chờ", "neutral")
        self.badge_models = StatusBadge("Model: —", "neutral")
        self.badge_qdrant = StatusBadge("Qdrant: —", "neutral")
        self.badge_camera = StatusBadge("Camera: Trống", "neutral")
        for b in (self.badge_init, self.badge_models, self.badge_qdrant, self.badge_camera):
            sl.addWidget(b)
        sl.addStretch(1)
        layout.addWidget(status_card)

        # Config summary card
        cfg_card = QFrame()
        cfg_card.setObjectName("SurfaceCard")
        form = QFormLayout(cfg_card)
        form.setContentsMargins(18, 16, 18, 16)
        form.setSpacing(10)
        cfg = self.controller.get_runtime_config()
        form.addRow("Model gói:", QLabel(cfg["model"]))
        form.addRow("Execution Provider:", QLabel(f"{cfg['active_provider']} ({', '.join(cfg['providers'])})"))
        form.addRow("Embedding Dim:", QLabel(str(cfg["embedding_dim"])))
        form.addRow("Similarity Threshold:", QLabel(str(cfg["similarity_threshold"])))
        form.addRow("Ambiguity Gap:", QLabel(str(cfg["ambiguity_gap"])))
        form.addRow("Top-K Search:", QLabel(str(cfg["top_k"])))
        form.addRow("Detection Size:", QLabel(str(cfg["det_size"])))
        form.addRow("Detection Threshold:", QLabel(str(cfg["det_thresh"])))
        layout.addWidget(cfg_card)

        self.lbl_note = QLabel("Nhấn 'Kiểm tra trạng thái' để đồng bộ health check từ backend.")
        self.lbl_note.setObjectName("MutedLabel")
        layout.addWidget(self.lbl_note)
        layout.addStretch(1)

    def refresh_data(self) -> None:
        if not self.controller.is_initialized:
            self.badge_init.set_status("Hệ thống: Chưa bật", "neutral")
            self.lbl_note.setText("Backend chưa khởi tạo — không có model nào đang được nạp.")
            return
        res = self.controller.health_check()
        h = res.data
        if h is None:
            self.lbl_note.setText(res.message or "Không thể lấy trạng thái.")
            return
        self.badge_init.set_status("Hệ thống: OK" if h.initialized else "Chưa bật", "success" if h.initialized else "warning")
        self.badge_models.set_status("Model: OK" if h.models_ok else "Model: Chưa nạp", "success" if h.models_ok else "warning")
        self.badge_qdrant.set_status(
            f"Qdrant: {h.details.get('qdrant_vectors', 0)} vectors" if h.qdrant_ok else "Qdrant: Lỗi",
            "success" if h.qdrant_ok else "danger",
        )
        cam_owner = h.camera_owner or "Trống"
        self.badge_camera.set_status(f"Camera: {cam_owner}", "warning" if h.camera_owner else "info")
        self.lbl_note.setText(res.message or f"Kiểm tra thành công · RAM: {h.ram_mb:.1f} MB")
