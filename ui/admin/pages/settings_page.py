"""Admin Settings & SQLite Backup page (Phase 2)."""

from pathlib import Path

from PySide6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from application.controllers.admin_controller import AdminController
from ui.components.dialogs import show_error, show_info, show_warning


class SettingsPage(QWidget):
    """Trang cấu hình đường dẫn dữ liệu, camera và sao lưu SQLite."""

    route_key = "settings"

    def __init__(self, controller: AdminController, parent=None):
        super().__init__(parent)
        self.controller = controller

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        header = QLabel("Cài đặt & Sao lưu")
        header.setObjectName("HeadingLabel")
        layout.addWidget(header)

        desc = QLabel("Thông tin đường dẫn lưu trữ dữ liệu, cấu hình camera và sao lưu cơ sở dữ liệu SQLite.")
        desc.setObjectName("MutedLabel")
        layout.addWidget(desc)

        # Paths card
        card = QFrame()
        card.setObjectName("SurfaceCard")
        form = QFormLayout(card)
        form.setContentsMargins(18, 16, 18, 16)
        form.setSpacing(10)
        cfg = self.controller.get_runtime_config()
        form.addRow("Thư mục dữ liệu (DATA_DIR):", QLabel(cfg["data_dir"]))
        form.addRow("Qdrant Mode:", QLabel(cfg["qdrant_mode"]))
        form.addRow("Qdrant Local Path:", QLabel(cfg["qdrant_local_path"]))
        form.addRow("Qdrant Collection:", QLabel(cfg["qdrant_collection"]))
        form.addRow("Thư mục model (MODEL_DIR):", QLabel(cfg["model_dir"]))
        form.addRow("Thư mục log (LOGS_DIR):", QLabel(cfg["logs_dir"]))
        form.addRow("Nguồn Camera:", QLabel(cfg["camera_source"]))
        form.addRow("Độ phân giải Camera:", QLabel(f"{cfg['frame_width']} × {cfg['frame_height']}"))
        layout.addWidget(card)

        # Backup card
        backup_card = QFrame()
        backup_card.setObjectName("SurfaceCard")
        bl = QHBoxLayout(backup_card)
        bl.setContentsMargins(16, 14, 16, 14)
        info_box = QVBoxLayout()
        info_box.addWidget(QLabel("Sao lưu cơ sở dữ liệu chấm công (SQLite)"))
        self.lbl_backup = QLabel("Tạo bản sao dự phòng an toàn cho file attendance.db.")
        self.lbl_backup.setObjectName("MutedLabel")
        info_box.addWidget(self.lbl_backup)
        bl.addLayout(info_box, 1)

        self.btn_backup = QPushButton("Sao lưu ngay...")
        self.btn_backup.setProperty("variant", "primary")
        self.btn_backup.clicked.connect(self._backup_now)
        bl.addWidget(self.btn_backup)
        layout.addWidget(backup_card)

        layout.addStretch(1)

    def refresh_data(self) -> None:
        pass

    def _backup_now(self) -> None:
        if not self.controller.is_initialized:
            show_warning(self, "Chưa sẵn sàng", "Hệ thống backend chưa được khởi tạo.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu bản sao lưu SQLite")
        if not folder:
            return  # người dùng bấm Hủy
        res = self.controller.backup_database(backup_dir=Path(folder))
        if res.ok:
            self.lbl_backup.setText(res.message)
            show_info(self, "Sao lưu thành công", res.message)
        else:
            self.lbl_backup.setText(res.message)
            show_error(self, "Sao lưu thất bại", res.message or "Không thể tạo bản sao lưu.")
