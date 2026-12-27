"""Admin Reports & CSV Export page (Phase 2)."""

from typing import Optional

from PySide6.QtCore import QDate, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDateEdit,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from application.controllers.admin_controller import AdminController
from ui.components.data_table import DataTable, date_text
from ui.components.dialogs import show_error, show_info, show_warning
from ui.components.stat_card import StatCard


class ReportsPage(QWidget):
    """Trang báo cáo tổng hợp chấm công và xuất file CSV (UTF-8 BOM)."""

    route_key = "reports"
    _preview_done = Signal(object)
    _export_done = Signal(object, str)

    def __init__(self, controller: AdminController, parent=None):
        super().__init__(parent)
        self.controller = controller
        self._preview_done.connect(self._on_preview_result)
        self._export_done.connect(self._on_export_result)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(36, 30, 36, 28)
        layout.setSpacing(14)

        header = QLabel("Báo cáo")
        header.setObjectName("HeadingLabel")
        layout.addWidget(header)

        desc = QLabel("Tổng hợp giờ làm và xuất ra file mở được bằng Excel.")
        desc.setObjectName("MutedLabel")
        layout.addWidget(desc)

        # Filter & Export bar
        card = QFrame()
        card.setObjectName("SurfaceCard")
        fl = QHBoxLayout(card)
        fl.setContentsMargins(12, 10, 12, 10)
        fl.setSpacing(8)

        self.edt_search = QLineEdit()
        self.edt_search.setPlaceholderText("Tìm theo mã hoặc họ tên")
        fl.addWidget(self.edt_search, 1)

        today_q = QDate.fromString(self.controller.today_vn(), "dd/MM/yyyy")
        fl.addWidget(QLabel("Từ"))
        self.dt_start = QDateEdit(today_q)
        self.dt_start.setCalendarPopup(True)
        self.dt_start.setDisplayFormat("dd/MM/yyyy")
        fl.addWidget(self.dt_start)

        fl.addWidget(QLabel("đến"))
        self.dt_end = QDateEdit(today_q)
        self.dt_end.setCalendarPopup(True)
        self.dt_end.setDisplayFormat("dd/MM/yyyy")
        fl.addWidget(self.dt_end)

        self.chk_all = QCheckBox("Tất cả ngày")
        self.chk_all.toggled.connect(self._toggle_dates)
        fl.addWidget(self.chk_all)

        self.btn_preview = QPushButton("Xem trước")
        self.btn_preview.clicked.connect(self.refresh_data)
        fl.addWidget(self.btn_preview)

        self.btn_export = QPushButton("Xuất Excel (CSV)")
        self.btn_export.setProperty("variant", "primary")
        self.btn_export.clicked.connect(self.export_csv)
        fl.addWidget(self.btn_export)

        layout.addWidget(card)

        # KPI cards
        kpis = QHBoxLayout()
        kpis.setSpacing(12)
        self.card_total = StatCard("Lượt chấm công", "–", " ")
        self.card_completed = StatCard("Đã ra", "–", " ")
        self.card_open = StatCard("Chưa ra", "–", " ")
        self.card_hours = StatCard("Tổng giờ làm", "–", " ")
        for c in (self.card_total, self.card_completed, self.card_open, self.card_hours):
            kpis.addWidget(c)
        layout.addLayout(kpis)

        self.lbl_status = QLabel("Chọn khoảng ngày rồi bấm Xem trước.")
        self.lbl_status.setObjectName("MutedLabel")
        layout.addWidget(self.lbl_status)

        self.table = DataTable(
            ["Ngày", "Mã nhân viên", "Họ và tên", "Giờ vào", "Giờ ra", "Thời gian làm", "Ghi chú"],
            widths=[115, 130, None, 95, 95, 125, 150],
        )
        layout.addWidget(self.table, 1)

    def _toggle_dates(self, use_all: bool) -> None:
        self.dt_start.setEnabled(not use_all)
        self.dt_end.setEnabled(not use_all)

    def _get_filters(self) -> tuple[Optional[str], Optional[str], Optional[str]]:
        if self.chk_all.isChecked():
            start_d, end_d = None, None
        else:
            start_d = self.dt_start.date().toString("yyyy-MM-dd")
            end_d = self.dt_end.date().toString("yyyy-MM-dd")
        return start_d, end_d, self.edt_search.text().strip() or None

    def refresh_data(self) -> None:
        if not self.controller.is_initialized:
            self.lbl_status.setText("Ứng dụng đang khởi động.")
            return
        start_d, end_d, search_q = self._get_filters()
        self.lbl_status.setText("Đang tổng hợp báo cáo...")
        self.controller.query_attendance_async(
            callback=self._preview_done.emit,
            start_date=start_d,
            end_date=end_d,
            search=search_q,
            page=1,
            page_size=200,
        )

    def _on_preview_result(self, res) -> None:
        if not res.ok or not res.data:
            self.lbl_status.setText(res.message or "Lỗi tổng hợp báo cáo.")
            self.table.set_rows([])
            return

        records = res.data.get("records", [])
        total = int(res.data.get("total_records", len(records)))
        completed = sum(1 for r in records if r.get("check_out_vn"))
        open_cnt = len(records) - completed
        total_sec = sum(int(r.get("work_seconds") or 0) for r in records if r.get("check_out_vn"))

        self.card_total.set_value(str(total), f"Đang xem {len(records)} lượt")
        self.card_completed.set_value(str(completed))
        self.card_open.set_value(str(open_cnt))
        self.card_hours.set_value(self.controller.format_duration(total_sec))

        rows = [
            (
                date_text(r.get("date")),
                r.get("employee_id") or "",
                r.get("full_name") or "",
                r.get("check_in_vn") or "–",
                r.get("check_out_vn") or "Chưa ra",
                r.get("work_duration") if r.get("check_out_vn") else "–",
                r.get("note") or "",
            )
            for r in records
        ]
        self.table.set_rows(rows)
        self.lbl_status.setText("" if len(records) == total else f"Bảng chỉ hiện {len(records)} trong {total} lượt. File xuất ra có đủ.")

    def export_csv(self) -> None:
        if not self.controller.is_initialized:
            show_warning(self, "Chưa sẵn sàng", "Hệ thống backend chưa được khởi tạo.")
            return
        start_d, end_d, search_q = self._get_filters()
        default_name = f"attendance_report_{start_d or self.controller.today_vn()}.csv"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Lưu báo cáo chấm công",
            default_name,
            "CSV Files (*.csv)",
        )
        if not path:
            return
        self.btn_export.setEnabled(False)
        self.lbl_status.setText("Đang xuất file CSV...")
        self.controller.export_attendance_csv_async(
            output_path=path,
            callback=lambda res: self._export_done.emit(res, path),
            start_date=start_d,
            end_date=end_d,
            search=search_q,
        )

    def _on_export_result(self, res, path: str) -> None:
        self.btn_export.setEnabled(True)
        if res.ok:
            count = res.data if res.data is not None else 0
            self.lbl_status.setText(f"Đã xuất {count} bản ghi ra {path}")
            show_info(self, "Xuất CSV thành công", f"Đã xuất {count} bản ghi ra:\n{path}")
        else:
            self.lbl_status.setText(res.message or "Xuất CSV thất bại.")
            show_error(self, "Xuất CSV thất bại", res.message or "Không thể ghi file CSV.")
