"""Trang Tổng quan: hôm nay ai đang làm, ai đã về, ai chưa vào."""

from datetime import datetime
from typing import Dict, List, Optional

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from application.controllers.admin_controller import AdminController
from ui.components.day_timeline import DayRow, DayTimeline

_WEEKDAYS = ("Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật")


def _minutes(clock: Optional[str]) -> Optional[int]:
    if not clock:
        return None
    hours, minutes = clock.split(":")[:2]
    return int(hours) * 60 + int(minutes)


def build_day_rows(records: List[Dict], employees: Dict[str, str]) -> List[DayRow]:
    """Gộp các phiên trong ngày theo người. Đang làm xếp trước, rồi đã về, cuối cùng là chưa vào."""
    rows = {emp_id: DayRow(emp_id, name) for emp_id, name in employees.items()}
    for rec in sorted(records, key=lambda r: r.get("check_in_vn") or ""):
        start = _minutes(rec.get("check_in_vn"))
        if start is None:
            continue
        emp_id = rec.get("employee_id") or ""
        row = rows.setdefault(emp_id, DayRow(emp_id, rec.get("full_name") or emp_id))
        end = _minutes(rec.get("check_out_vn"))
        if end is not None and end < start:
            end += 24 * 60  # ca qua đêm
        row.spans.append((start, end))
    return sorted(
        rows.values(),
        key=lambda r: (0 if r.is_working else 1 if r.spans else 2, r.spans[0][0] if r.spans else 0, r.full_name),
    )


class DashboardPage(QWidget):
    route_key = "dashboard"
    REFRESH_MS = 15000

    def __init__(self, controller: AdminController, parent=None):
        super().__init__(parent)
        self.controller = controller

        layout = QVBoxLayout(self)
        layout.setContentsMargins(36, 30, 36, 28)
        layout.setSpacing(0)

        top = QHBoxLayout()
        self.lbl_date = QLabel("")
        self.lbl_date.setObjectName("HeadingLabel")
        top.addWidget(self.lbl_date, 1)
        self.btn_refresh = QPushButton("Cập nhật")
        self.btn_refresh.clicked.connect(lambda: self.refresh_data())
        top.addWidget(self.btn_refresh)
        layout.addLayout(top)
        layout.addSpacing(10)

        hero = QHBoxLayout()
        hero.setSpacing(20)
        self.lbl_working = QLabel("–")
        self.lbl_working.setObjectName("HeroFigure")
        hero.addWidget(self.lbl_working)
        words = QVBoxLayout()
        words.setSpacing(2)
        words.addStretch(1)
        self.lbl_headline = QLabel("người đang làm việc")
        self.lbl_headline.setObjectName("HeroText")
        self.lbl_summary = QLabel("")
        self.lbl_summary.setObjectName("MutedLabel")
        words.addWidget(self.lbl_headline)
        words.addWidget(self.lbl_summary)
        words.addStretch(1)
        hero.addLayout(words, 1)
        layout.addLayout(hero)
        layout.addSpacing(10)

        self.notice = QFrame()
        self.notice.setObjectName("NoticeBar")
        notice_layout = QHBoxLayout(self.notice)
        notice_layout.setContentsMargins(16, 10, 16, 10)
        self.lbl_notice = QLabel("")
        self.lbl_notice.setWordWrap(True)
        notice_layout.addWidget(self.lbl_notice)
        self.notice.hide()
        layout.addWidget(self.notice)
        layout.addSpacing(8)

        self.timeline = DayTimeline()
        card = QFrame()
        card.setObjectName("SurfaceCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(24, 14, 16, 14)
        self.lbl_empty = QLabel("Chưa có nhân viên. Vào trang Nhân viên để đăng ký người đầu tiên.")
        self.lbl_empty.setObjectName("MutedLabel")
        self.lbl_empty.hide()
        card_layout.addWidget(self.lbl_empty)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
        holder = QWidget()
        holder_layout = QVBoxLayout(holder)
        holder_layout.setContentsMargins(0, 0, 0, 0)
        holder_layout.addWidget(self.timeline)
        holder_layout.addStretch(1)
        scroll.setWidget(holder)
        card_layout.addWidget(scroll, 1)
        layout.addWidget(card, 1)

        self._timer = QTimer(self)
        self._timer.setInterval(self.REFRESH_MS)
        self._timer.timeout.connect(self.refresh_data)
        self._show_date(self.controller.today_vn())
        self.show_starting()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(event)

    # ---- Trạng thái ứng dụng ----

    def show_starting(self) -> None:
        self.notice.hide()
        self.lbl_summary.setText("Ứng dụng đang khởi động, mất khoảng vài giây.")

    def show_problem(self, message: str) -> None:
        self.lbl_notice.setText(message)
        self.notice.show()

    def _show_date(self, day: str) -> None:
        date = datetime.strptime(day, "%Y-%m-%d")
        self.lbl_date.setText(f"{_WEEKDAYS[date.weekday()]}, {date.day} tháng {date.month}")

    # ---- Dữ liệu ----

    def refresh_data(self, target_date: Optional[str] = None) -> None:
        if not self.controller.is_initialized:
            self.show_starting()
            return
        today = self.controller.today_vn()
        day = target_date or today
        self._show_date(day)
        problems = []

        emp_res = self.controller.list_employees()
        employees = {e.employee_id: e.full_name for e in (emp_res.data or [])} if emp_res.ok else {}
        rec_res = self.controller.query_attendance(start_date=day, end_date=day, page=1, page_size=500)
        records = rec_res.data.get("records", []) if rec_res.ok and rec_res.data else []
        if not rec_res.ok:
            problems.append(rec_res.message or "Không đọc được chấm công hôm nay.")

        health = self.controller.health_check()
        if health.data is not None:
            if not health.data.qdrant_ok:
                problems.append("Mất kết nối dữ liệu khuôn mặt (Qdrant). Chưa thể nhận diện.")
            if not health.data.sqlite_ok:
                problems.append("Không mở được dữ liệu chấm công (SQLite).")
            if not health.data.models_ok:
                problems.append("Chưa nạp được mô hình nhận diện.")
        elif not health.ok:
            problems.append(health.message)
        if not emp_res.ok and not problems:
            problems.append(emp_res.message or "Không đọc được danh sách nhân viên.")

        rows = build_day_rows(records, employees)
        now = datetime.now()
        self.timeline.set_rows(rows, now.hour * 60 + now.minute if day == today else None)
        self.timeline.setVisible(bool(rows))
        self.lbl_empty.setVisible(not rows and emp_res.ok)

        working = sum(r.is_working for r in rows)
        gone = sum(bool(r.spans) and not r.is_working for r in rows)
        absent = sum(not r.spans for r in rows)
        self.lbl_working.setText(str(working))
        self.lbl_summary.setText(
            f"{gone} người đã về, {absent} người chưa vào." if emp_res.ok
            else f"{gone} người đã về. Chưa đọc được danh sách nhân viên."
        )
        if problems:
            self.show_problem(" ".join(problems))
        else:
            self.notice.hide()
