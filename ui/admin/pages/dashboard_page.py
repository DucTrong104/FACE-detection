"""Admin Dashboard overview page (Phase 2)."""

from typing import Optional

from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from application.controllers.admin_controller import AdminController
from ui.components.data_table import DataTable
from ui.components.stat_card import StatCard
from ui.components.status_badge import StatusBadge


class DashboardPage(QWidget):
    """Trang Tổng quan: KPI nhân viên, chấm công hôm nay và trạng thái hệ thống."""

    route_key = "dashboard"

    def __init__(self, controller: AdminController, parent=None):
        super().__init__(parent)
        self.controller = controller

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        # Header row
        header_row = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Tổng quan hệ thống")
        title.setObjectName("HeadingLabel")
        subtitle = QLabel("Thống kê nhân viên, lượt chấm công trong ngày (GMT+7) và tình trạng tài nguyên.")
        subtitle.setObjectName("MutedLabel")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header_row.addLayout(title_box, 1)

        self.btn_refresh = QPushButton("↻ Làm mới")
        self.btn_refresh.setProperty("variant", "primary")
        self.btn_refresh.clicked.connect(self.refresh_data)
        header_row.addWidget(self.btn_refresh)
        layout.addLayout(header_row)

        # KPI Cards
        cards = QHBoxLayout()
        cards.setSpacing(12)
        self.card_total_emp = StatCard("Tổng nhân viên", "—", "Dữ liệu từ Qdrant")
        self.card_checked_in = StatCard("Nhân viên đã vào", "—", f"Ngày {self.controller.today_vn()}")
        self.card_open_sessions = StatCard("Phiên đang mở", "—", "Chưa Check-out")
        self.card_system = StatCard("Trạng thái hệ thống", "Chờ", "Qdrant / SQLite / Model")
        for c in (
            self.card_total_emp,
            self.card_checked_in,
            self.card_open_sessions,
            self.card_system,
        ):
            cards.addWidget(c)
        layout.addLayout(cards)

        # System health banner card
        health_card = QFrame()
        health_card.setObjectName("SurfaceCard")
        health_layout = QHBoxLayout(health_card)
        health_layout.setContentsMargins(16, 12, 16, 12)
        self.lbl_health_msg = QLabel("Nhấn 'Làm mới' để tải dữ liệu khi hệ thống đã khởi tạo.")
        self.lbl_health_msg.setObjectName("MutedLabel")
        health_layout.addWidget(self.lbl_health_msg, 1)
        self.badge_qdrant = StatusBadge("Qdrant: —", level="neutral")
        self.badge_sqlite = StatusBadge("SQLite: —", level="neutral")
        self.badge_models = StatusBadge("Model: —", level="neutral")
        health_layout.addWidget(self.badge_qdrant)
        health_layout.addWidget(self.badge_sqlite)
        health_layout.addWidget(self.badge_models)
        layout.addWidget(health_card)

        # Recent attendance table
        recent_title = QLabel("Chấm công gần đây hôm nay")
        recent_title.setStyleSheet("font-size: 14px; font-weight: 600;")
        layout.addWidget(recent_title)

        self.recent_table = DataTable(
            ["Ngày", "Mã NV", "Họ và tên", "Check-in (GMT+7)", "Check-out (GMT+7)", "Thời gian làm"]
        )
        layout.addWidget(self.recent_table, 1)

    def refresh_data(self, target_date: Optional[str] = None) -> None:
        """Tải lại thống kê tổng quan, trạng thái sức khỏe và chấm công gần đây."""
        if not self.controller.is_initialized:
            self.card_system.set_value("Chưa bật", "Backend chưa khởi tạo")
            self.lbl_health_msg.setText("Hệ thống backend chưa được khởi tạo (ResourceContainer chưa sẵn sàng).")
            self.badge_qdrant.set_status("Qdrant: Chờ", "neutral")
            self.badge_sqlite.set_status("SQLite: Chờ", "neutral")
            self.badge_models.set_status("Model: Chờ", "neutral")
            return

        day = target_date or self.controller.today_vn()
        summary_res = self.controller.get_dashboard_summary(target_date=day)
        if summary_res.ok and summary_res.data:
            s = summary_res.data
            total_emp = s.get("total_employees")
            emp_text = str(total_emp) if total_emp is not None else "N/A"
            self.card_total_emp.set_value(emp_text, "Nhân viên trong Qdrant")
            self.card_checked_in.set_value(
                str(s.get("employees_present", s.get("checked_in", 0))),
                f"{s.get('checked_in', 0)} phiên · Ngày {s.get('date', day)}",
            )
            self.card_open_sessions.set_value(str(s.get("not_checked_out", 0)), f"Đã ra: {s.get('checked_out', 0)}")
        else:
            self.card_checked_in.set_value("—", "Lỗi truy vấn")
            self.lbl_health_msg.setText(summary_res.message or "Không thể tải thống kê chấm công.")

        health_res = self.controller.health_check()
        h = health_res.data
        if h is not None:
            self.badge_qdrant.set_status("Qdrant: OK" if h.qdrant_ok else "Qdrant: Lỗi", "success" if h.qdrant_ok else "danger")
            self.badge_sqlite.set_status("SQLite: OK" if h.sqlite_ok else "SQLite: Lỗi", "success" if h.sqlite_ok else "danger")
            self.badge_models.set_status("Model: OK" if h.models_ok else "Model: Lỗi", "success" if h.models_ok else "warning")
            if health_res.ok:
                self.card_system.set_value("Sẵn sàng", f"RAM: {h.ram_mb:.0f} MB")
                self.lbl_health_msg.setText(f"Tất cả thành phần hoạt động bình thường · RAM tiến trình: {h.ram_mb:.1f} MB")
            else:
                self.card_system.set_value("Cảnh báo", "Kiểm tra thành phần")
                self.lbl_health_msg.setText(health_res.message)

        rec_res = self.controller.query_attendance(start_date=day, end_date=day, page=1, page_size=15)
        if rec_res.ok and rec_res.data:
            rows = []
            for r in rec_res.data.get("records", []):
                co = r.get("check_out_vn") or "Chưa ra"
                dur = r.get("work_duration") if r.get("check_out_vn") else "--"
                rows.append((
                    r.get("date") or "",
                    r.get("employee_id") or "",
                    r.get("full_name") or "",
                    r.get("check_in_vn") or "--",
                    co,
                    dur,
                ))
            self.recent_table.set_rows(rows)
        else:
            self.recent_table.set_rows([])
