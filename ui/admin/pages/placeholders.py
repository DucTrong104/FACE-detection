"""Placeholder pages for Phase 1 Admin Dashboard skeleton."""

from typing import List, Tuple

from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from application.controllers.admin_controller import AdminController
from ui.components.data_table import DataTable
from ui.components.stat_card import StatCard
from ui.components.status_badge import StatusBadge

ADMIN_ROUTES: List[Tuple[str, str]] = [
    ("dashboard", "Tổng quan"),
    ("employees", "Nhân viên"),
    ("recognition", "Nhận diện"),
    ("attendance", "Chấm công"),
    ("reports", "Báo cáo"),
    ("settings", "Cài đặt"),
]


class PlaceholderPage(QWidget):
    """Trang khung cho giao diện Quản trị (Phase 1)."""

    def __init__(self, route_key: str, title: str, description: str, controller: AdminController, parent=None):
        super().__init__(parent)
        self.route_key = route_key
        self.controller = controller

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        header = QLabel(title)
        header.setObjectName("HeadingLabel")
        layout.addWidget(header)

        desc = QLabel(description)
        desc.setObjectName("MutedLabel")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        if route_key == "dashboard":
            cards = QHBoxLayout()
            cards.setSpacing(12)
            cards.addWidget(StatCard("Tổng nhân viên", "—", "Tải qua service"))
            cards.addWidget(StatCard("Check-in hôm nay", "—", "Tải qua service"))
            cards.addWidget(StatCard("Phiên đang mở", "—", "Tải qua service"))
            cards.addWidget(StatCard("Trạng thái hệ thống", "Đang chờ", "Qdrant / SQLite / Model"))
            layout.addLayout(cards)
        elif route_key in ("employees", "attendance", "reports"):
            table = DataTable(["Cột 1", "Cột 2", "Cột 3", "Trạng thái"])
            table.set_rows([])
            layout.addWidget(table)

        card = QFrame()
        card.setObjectName("SurfaceCard")
        card_layout = QHBoxLayout(card)
        card_layout.setContentsMargins(16, 14, 16, 14)
        card_layout.addWidget(QLabel(f"Trang '{title}' đã kết nối AdminController"))
        card_layout.addStretch(1)
        card_layout.addWidget(StatusBadge("Khung Phase 1", level="info"))
        layout.addWidget(card)

        layout.addStretch(1)


def create_admin_pages(controller: AdminController) -> dict[str, QWidget]:
    """Create the six Phase 1 Admin placeholder pages."""
    descriptions = {
        "dashboard": "Tổng quan nhân viên, lượt chấm công hôm nay và trạng thái hệ thống.",
        "employees": "Quản lý danh sách, tìm kiếm, đăng ký, thay thế dữ liệu khuôn mặt và xóa nhân viên.",
        "recognition": "Kiểm tra nhận diện và trạng thái pipeline.",
        "attendance": "Tra cứu lịch sử chấm công, lọc ngày/nhân viên và phiên chưa check-out.",
        "reports": "Báo cáo chấm công và xuất dữ liệu CSV.",
        "settings": "Cấu hình nhận diện, camera, đường dẫn dữ liệu và sao lưu.",
    }
    pages: dict[str, QWidget] = {}
    for key, label in ADMIN_ROUTES:
        pages[key] = PlaceholderPage(key, label, descriptions[key], controller)
    return pages
