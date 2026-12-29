"""Trang Cảnh báo: các lượt chấm công bị gắn cờ, kèm ảnh chụp lúc đó."""

from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QCheckBox, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from application.controllers.admin_controller import AdminController
from ui.components.data_table import DataTable
from ui.components.dialogs import show_confirm, show_error

_KIND_TEXT = {
    "fake": "Nghi dùng ảnh hoặc màn hình",
    "repeated_failure": "Xác thực thất bại nhiều lần",
    "unknown_face": "Khuôn mặt lạ thử nhiều lần",
}
_SHORT_TEXT = {"fake": "Nghi giả mạo", "repeated_failure": "Thất bại nhiều", "unknown_face": "Người lạ"}


class AlertPhoto(QLabel):
    """Ảnh co theo khung, giữ nguyên tỉ lệ."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap = QPixmap()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(300, 200)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

    def show_photo(self, path: Optional[str], empty_text: str) -> None:
        self._pixmap = QPixmap(path) if path else QPixmap()
        if self._pixmap.isNull():
            self.setText(empty_text)
        else:
            self._fit()

    def _fit(self) -> None:
        if not self._pixmap.isNull():
            self.setPixmap(self._pixmap.scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
            ))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._fit()


class AlertsPage(QWidget):
    route_key = "alerts"
    alerts_changed = Signal()

    def __init__(self, controller: AdminController, parent=None):
        super().__init__(parent)
        self.controller = controller
        self._alerts: List[Dict[str, Any]] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(36, 30, 36, 28)
        layout.setSpacing(14)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        title = QLabel("Cảnh báo")
        title.setObjectName("HeadingLabel")
        titles.addWidget(title)
        self.lbl_status = QLabel("")
        self.lbl_status.setObjectName("MutedLabel")
        titles.addWidget(self.lbl_status)
        header.addLayout(titles, 1)
        self.chk_unseen = QCheckBox("Chỉ mục chưa xem")
        self.chk_unseen.toggled.connect(lambda _on: self.refresh_data())
        header.addWidget(self.chk_unseen)
        self.btn_refresh = QPushButton("Cập nhật")
        self.btn_refresh.clicked.connect(lambda: self.refresh_data())
        header.addWidget(self.btn_refresh)
        layout.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(16)
        self.table = DataTable(["Thời gian", "Khuôn mặt giống", "Lý do"], widths=[125, None, 135])
        self.table.itemSelectionChanged.connect(self._show_selected)
        body.addWidget(self.table, 1)

        card = QFrame()
        card.setObjectName("SurfaceCard")
        side = QVBoxLayout(card)
        side.setContentsMargins(16, 16, 16, 16)
        side.setSpacing(10)
        self.photo = AlertPhoto()
        side.addWidget(self.photo, 1)
        self.lbl_detail = QLabel("")
        self.lbl_detail.setWordWrap(True)
        side.addWidget(self.lbl_detail)
        buttons = QHBoxLayout()
        self.btn_seen = QPushButton("Đã xem")
        self.btn_seen.setProperty("variant", "primary")
        self.btn_seen.clicked.connect(self._mark_seen)
        self.btn_delete = QPushButton("Xóa")
        self.btn_delete.setProperty("variant", "danger")
        self.btn_delete.clicked.connect(self._delete)
        buttons.addWidget(self.btn_seen)
        buttons.addWidget(self.btn_delete)
        buttons.addStretch(1)
        side.addLayout(buttons)
        body.addWidget(card, 1)
        layout.addLayout(body, 1)
        self._show_selected()

    @property
    def selected(self) -> Optional[Dict[str, Any]]:
        row = self.table.currentRow()
        return self._alerts[row] if 0 <= row < len(self._alerts) else None

    def refresh_data(self) -> None:
        if not self.controller.is_initialized:
            self.lbl_status.setText("Ứng dụng đang khởi động.")
            return
        keep = self.selected["id"] if self.selected else None
        res = self.controller.list_alerts(only_unseen=self.chk_unseen.isChecked())
        self._alerts = res.data or []
        self.table.blockSignals(True)
        self.table.set_rows([
            (a["time_vn"], self._who(a), _SHORT_TEXT.get(a["kind"], a["kind"])) for a in self._alerts
        ])
        for row, alert in enumerate(self._alerts):
            for col in range(self.table.columnCount()):
                item = self.table.item(row, col)
                font = item.font()
                font.setBold(not alert["seen"])
                item.setFont(font)
        ids = [a["id"] for a in self._alerts]
        if ids:
            self.table.selectRow(ids.index(keep) if keep in ids else 0)
        self.table.blockSignals(False)
        if not res.ok:
            self.lbl_status.setText(res.message)
        else:
            unseen = sum(not a["seen"] for a in self._alerts)
            self.lbl_status.setText(
                f"{unseen} mục chưa xem. Ảnh tự xóa sau {self.controller.alert_keep_days} ngày."
                if self._alerts else "Chưa có lượt nào bị gắn cờ."
            )
        self._show_selected()
        self.alerts_changed.emit()

    @staticmethod
    def _who(alert: Dict[str, Any]) -> str:
        if not alert["employee_id"]:
            return "Không nhận ra"
        return f"{alert['full_name'] or alert['employee_id']} ({alert['employee_id']})"

    def _show_selected(self) -> None:
        alert = self.selected
        self.btn_seen.setEnabled(alert is not None and not alert["seen"])
        self.btn_delete.setEnabled(alert is not None)
        if alert is None:
            self.photo.show_photo(None, "Chọn một dòng để xem ảnh.")
            self.lbl_detail.setText("")
            return
        self.photo.show_photo(alert["image_path"], "Không có ảnh.")
        lines = [self._who(alert), _KIND_TEXT.get(alert["kind"], alert["kind"])]
        if alert["failures"]:
            lines.append(f"Số lần thất bại: {alert['failures']}")
        if alert["real_score"] is not None:
            lines.append(f"Điểm người thật: {alert['real_score']:.2f}")
        if alert["employee_id"]:
            lines.append("Người trong ảnh có thể không phải nhân viên này. Hãy xem ảnh trước khi kết luận.")
        self.lbl_detail.setText("\n".join(lines))

    def _mark_seen(self) -> None:
        if self.selected:
            self._after(self.controller.mark_alert_seen(self.selected["id"]))

    def _delete(self) -> None:
        if self.selected and show_confirm(self, "Xóa cảnh báo", "Xóa vĩnh viễn cảnh báo này và ảnh của nó?"):
            self._after(self.controller.delete_alert(self.selected["id"]))

    def _after(self, res) -> None:
        if not res.ok:
            show_error(self, "Cảnh báo", res.message)
        self.refresh_data()
