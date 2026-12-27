"""Trang theo dõi đồng bộ: máy này, các thiết bị khác và mức phân phối từng nhân viên."""

import threading
from datetime import datetime

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QTabWidget, QVBoxLayout, QWidget

from application.controllers.admin_controller import AdminController
from ui.components.data_table import DataTable
from ui.components.stat_card import StatCard

_STATE_TEXT = {
    "starting": "Đang nối",
    "online": "Trực tuyến",
    "offline": "Mất kết nối",
    "config_error": "Sai cấu hình",
    "error": "Lỗi",
}


def _local_time(iso) -> str:
    return datetime.fromisoformat(iso).astimezone().strftime("%d/%m %H:%M:%S") if iso else "Chưa từng"


class SyncPage(QWidget):
    route_key = "sync"
    REFRESH_MS = 5000

    _overview_ready = Signal(object)

    def __init__(self, controller: AdminController, parent=None):
        super().__init__(parent)
        self.controller = controller
        self._loading = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        title = QLabel("Đồng bộ với máy chủ trung tâm")
        title.setObjectName("HeadingLabel")
        self.lbl_message = QLabel("")
        self.lbl_message.setObjectName("MutedLabel")
        self.lbl_message.setWordWrap(True)
        titles.addWidget(title)
        titles.addWidget(self.lbl_message)
        header.addLayout(titles, 1)
        self.btn_sync = QPushButton("Đồng bộ ngay")
        self.btn_sync.setProperty("variant", "primary")
        self.btn_sync.clicked.connect(self._sync_now)
        header.addWidget(self.btn_sync)
        layout.addLayout(header)

        cards = QHBoxLayout()
        cards.setSpacing(12)
        self.card_state = StatCard("Kết nối", "—", " ")
        self.card_attendance = StatCard("Chấm công chờ gửi", "—", " ")
        self.card_registrations = StatCard("Đăng ký chờ duyệt", "—", " ")
        self.card_clock = StatCard("Lệch giờ máy chủ", "—", " ")
        for card in (self.card_state, self.card_attendance, self.card_registrations, self.card_clock):
            cards.addWidget(card)
        layout.addLayout(cards)

        self.tabs = QTabWidget()
        self.tbl_devices = DataTable(
            ["Thiết bị", "Tên", "Lần cuối kết nối", "Còn chậm", "Chờ gửi", "Lệch giờ", "Tình trạng"]
        )
        self.tbl_employees = DataTable(["Mã NV", "Họ và tên", "Trạng thái", "Đăng ký tại", "Đã có trên"])
        self.tbl_rejected = DataTable(["Mã NV", "Họ và tên", "Lý do máy chủ từ chối"])
        self.tabs.addTab(self.tbl_devices, "Thiết bị")
        self.tabs.addTab(self.tbl_employees, "Nhân viên")
        self.tabs.addTab(self.tbl_rejected, "Bị từ chối ở máy này")
        layout.addWidget(self.tabs, 1)

        self._overview_ready.connect(self._show_overview)
        self._timer = QTimer(self)
        self._timer.setInterval(self.REFRESH_MS)
        self._timer.timeout.connect(self.refresh_data)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._timer.start()

    def hideEvent(self, event) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def _sync_now(self) -> None:
        self.controller.sync_now()
        self.lbl_message.setText("Đang đồng bộ...")
        QTimer.singleShot(1500, self.refresh_data)

    def refresh_data(self) -> None:
        snap = self.controller.get_sync_snapshot()
        self.btn_sync.setEnabled(snap["enabled"])
        if not snap["enabled"]:
            self.card_state.set_value("Đang tắt")
            self.lbl_message.setText(
                "Máy này đang chạy độc lập. Để đồng bộ nhiều máy, xem docs/central_sync.md và đặt SYNC_ENABLED=true."
            )
            return
        counts = snap["counts"]
        self.card_state.set_value(
            _STATE_TEXT.get(snap["state"], snap["state"]),
            f"Lần cuối: {snap['last_success']}" if snap["last_success"] else "Chưa đồng bộ lần nào",
        )
        self.card_attendance.set_value(
            str(counts.get("pending_attendance", 0)), f"Bị từ chối: {counts.get('rejected_attendance', 0)}"
        )
        self.card_registrations.set_value(
            str(counts.get("pending_registrations", 0)), f"Bị từ chối: {counts.get('rejected_registrations', 0)}"
        )
        offset = snap["clock_offset"]
        self.card_clock.set_value(
            "—" if offset is None else f"{round(offset):+d} s",
            "Hãy chỉnh lại giờ Windows" if offset is not None and abs(offset) > 60 else "Bình thường",
        )
        self.lbl_message.setText(snap["message"])
        self.tbl_rejected.set_rows([(r["employee_id"], r["full_name"], r["reason"]) for r in snap["rejected"]])
        self.tabs.setTabText(2, f"Bị từ chối ở máy này ({len(snap['rejected'])})")
        if snap["state"] == "online":
            self._load_overview()

    def _load_overview(self) -> None:
        if self._loading:
            return
        self._loading = True

        def _work() -> None:
            res = self.controller.get_central_overview()
            try:
                self._overview_ready.emit(res)
            except RuntimeError:
                pass  # cửa sổ đã đóng

        threading.Thread(target=_work, name="sync-overview", daemon=True).start()

    def _show_overview(self, res) -> None:
        self._loading = False
        if not res.ok:
            self.tbl_devices.set_rows([("—", res.message, "", "", "", "", "")])
            self.tbl_employees.set_rows([])
            return
        data = res.data
        rows = []
        for d in data["devices"]:
            pending = d["pending_attendance"] + d["pending_registrations"]
            offset = d["clock_offset_seconds"]
            if not d["is_active"]:
                state = "Đã thu hồi"
            elif d["last_error"]:
                state = d["last_error"]
            else:
                state = "Đã đồng bộ" if d["behind"] == 0 and pending == 0 and d["acked_at"] else "Chưa đồng bộ xong"
            rows.append((
                d["device_id"], d["name"], _local_time(d["last_seen_at"]), d["behind"], pending,
                "—" if offset is None else f"{round(offset):+d} s", state,
            ))
        self.tbl_devices.set_rows(rows)
        self.tbl_employees.set_rows([
            (
                e["employee_id"], e["full_name"], "Hoạt động" if e["status"] == "ACTIVE" else "Đã vô hiệu hóa",
                e["origin_device"], f"{e['synced_devices']}/{data['pull_devices']} máy",
            )
            for e in data["employees"]
        ])
