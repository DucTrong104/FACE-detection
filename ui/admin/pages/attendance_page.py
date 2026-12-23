"""Admin Attendance history & filtering page (Phase 2)."""

from typing import Optional

from PySide6.QtCore import QDate, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDateEdit,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from application.controllers.admin_controller import AdminController
from ui.components.data_table import DataTable
from ui.components.status_badge import StatusBadge

DEFAULT_PAGE_SIZE = 50


class AttendancePage(QWidget):
    """Trang tra cứu lịch sử chấm công, lọc theo ngày/mã NV và phiên chưa check-out."""

    route_key = "attendance"
    _query_done = Signal(object)

    def __init__(self, controller: AdminController, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.current_page = 1
        self.total_pages = 1
        self.total_records = 0

        self._query_done.connect(self._on_query_result)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)

        header = QLabel("Lịch sử chấm công")
        header.setObjectName("HeadingLabel")
        layout.addWidget(header)

        desc = QLabel("Tra cứu lịch sử vào/ra (GMT+7), lọc theo khoảng ngày, từ khóa và phiên chưa Check-out.")
        desc.setObjectName("MutedLabel")
        layout.addWidget(desc)

        # Filter bar
        filter_card = QFrame()
        filter_card.setObjectName("SurfaceCard")
        fl = QHBoxLayout(filter_card)
        fl.setContentsMargins(12, 10, 12, 10)
        fl.setSpacing(8)

        self.edt_search = QLineEdit()
        self.edt_search.setPlaceholderText("Tìm Mã NV / Họ tên...")
        self.edt_search.returnPressed.connect(self.apply_filters)
        fl.addWidget(self.edt_search, 1)

        today_q = QDate.fromString(self.controller.today_vn(), "yyyy-MM-dd")

        fl.addWidget(QLabel("Từ ngày:"))
        self.dt_start = QDateEdit(today_q)
        self.dt_start.setCalendarPopup(True)
        self.dt_start.setDisplayFormat("yyyy-MM-dd")
        fl.addWidget(self.dt_start)

        fl.addWidget(QLabel("Đến ngày:"))
        self.dt_end = QDateEdit(today_q)
        self.dt_end.setCalendarPopup(True)
        self.dt_end.setDisplayFormat("yyyy-MM-dd")
        fl.addWidget(self.dt_end)

        self.chk_all_dates = QCheckBox("Tất cả ngày")
        self.chk_all_dates.toggled.connect(self._toggle_date_inputs)
        fl.addWidget(self.chk_all_dates)

        self.chk_open_only = QCheckBox("Chưa Check-out")
        self.chk_open_only.toggled.connect(self.apply_filters)
        fl.addWidget(self.chk_open_only)

        self.btn_filter = QPushButton("Lọc")
        self.btn_filter.setProperty("variant", "primary")
        self.btn_filter.clicked.connect(self.apply_filters)
        fl.addWidget(self.btn_filter)

        self.btn_today = QPushButton("Hôm nay")
        self.btn_today.clicked.connect(self.reset_today)
        fl.addWidget(self.btn_today)

        layout.addWidget(filter_card)

        # Status row
        status_row = QHBoxLayout()
        self.lbl_status = QLabel("Sẵn sàng.")
        self.lbl_status.setObjectName("MutedLabel")
        status_row.addWidget(self.lbl_status, 1)
        self.badge_total = StatusBadge("0 bản ghi", level="info")
        status_row.addWidget(self.badge_total)
        layout.addLayout(status_row)

        # Table
        self.table = DataTable(
            ["Ngày", "Mã NV", "Họ và tên", "Check-in (GMT+7)", "Check-out (GMT+7)", "Thời gian làm", "Ghi chú"]
        )
        layout.addWidget(self.table, 1)

        # Pagination
        pager = QHBoxLayout()
        self.btn_prev = QPushButton("◀ Trang trước")
        self.btn_prev.clicked.connect(self.prev_page)
        self.lbl_page = QLabel("Trang 1 / 1 (Tổng: 0)")
        self.lbl_page.setObjectName("MutedLabel")
        self.btn_next = QPushButton("Trang sau ▶")
        self.btn_next.clicked.connect(self.next_page)
        pager.addWidget(self.btn_prev)
        pager.addStretch(1)
        pager.addWidget(self.lbl_page)
        pager.addStretch(1)
        pager.addWidget(self.btn_next)
        layout.addLayout(pager)

    def _toggle_date_inputs(self, use_all: bool) -> None:
        self.dt_start.setEnabled(not use_all)
        self.dt_end.setEnabled(not use_all)

    def _get_filters(self) -> tuple[Optional[str], Optional[str], Optional[str]]:
        if self.chk_all_dates.isChecked():
            start_d, end_d = None, None
        else:
            start_d = self.dt_start.date().toString("yyyy-MM-dd")
            end_d = self.dt_end.date().toString("yyyy-MM-dd")
        search_q = self.edt_search.text().strip() or None
        return start_d, end_d, search_q

    def apply_filters(self) -> None:
        self.current_page = 1
        self.refresh_data()

    def reset_today(self) -> None:
        today_q = QDate.fromString(self.controller.today_vn(), "yyyy-MM-dd")
        self.chk_all_dates.setChecked(False)
        self.chk_open_only.setChecked(False)
        self.edt_search.clear()
        self.dt_start.setDate(today_q)
        self.dt_end.setDate(today_q)
        self.apply_filters()

    def prev_page(self) -> None:
        if self.current_page > 1:
            self.current_page -= 1
            self.refresh_data()

    def next_page(self) -> None:
        if self.current_page < self.total_pages:
            self.current_page += 1
            self.refresh_data()

    def refresh_data(self) -> None:
        if not self.controller.is_initialized:
            self.lbl_status.setText("Hệ thống backend chưa khởi tạo.")
            return
        start_d, end_d, search_q = self._get_filters()
        self.lbl_status.setText("Đang tải dữ liệu...")
        self.controller.query_attendance_async(
            callback=self._query_done.emit,
            start_date=start_d,
            end_date=end_d,
            search=search_q,
            page=self.current_page,
            page_size=DEFAULT_PAGE_SIZE,
        )

    def _on_query_result(self, res) -> None:
        if not res.ok or not res.data:
            self.lbl_status.setText(res.message or "Lỗi truy vấn chấm công.")
            self.table.set_rows([])
            return

        payload = res.data
        records = payload.get("records", [])
        if self.chk_open_only.isChecked():
            records = [r for r in records if not r.get("check_out_vn")]

        self.current_page = int(payload.get("page", 1))
        self.total_pages = int(payload.get("total_pages", 1))
        self.total_records = int(payload.get("total_records", 0))

        rows = []
        for r in records:
            co = r.get("check_out_vn") or "Chưa ra"
            dur = r.get("work_duration") if r.get("check_out_vn") else "--"
            rows.append((
                r.get("date") or "",
                r.get("employee_id") or "",
                r.get("full_name") or "",
                r.get("check_in_vn") or "--",
                co,
                dur,
                r.get("note") or "",
            ))
        self.table.set_rows(rows)

        self.lbl_page.setText(f"Trang {self.current_page} / {self.total_pages} (Tổng: {self.total_records})")
        self.btn_prev.setEnabled(self.current_page > 1)
        self.btn_next.setEnabled(self.current_page < self.total_pages)
        self.badge_total.set_status(f"{len(rows)} hiển thị / {self.total_records} tổng", "info")
        self.lbl_status.setText("Đã cập nhật lịch sử chấm công.")
