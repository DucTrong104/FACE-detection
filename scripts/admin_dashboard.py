"""
OLPAI v1.4.0 — Basic Admin Dashboard & Attendance Reports (Tkinter).

Chạy độc lập với luồng camera real-time:
    python scripts/admin_dashboard.py
    python start.py --dashboard
"""

import math
import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.attendance_db import AttendanceDB, _today_vn
from core.vector_store import VectorStore

PAGE_SIZE = 200


def get_registered_employee_count() -> Optional[int]:
    """Lấy tổng số nhân viên đã đăng ký từ Qdrant; trả về None nếu Qdrant bị khóa/không khả dụng."""
    store = None
    try:
        store = VectorStore()
        store.initialize()
        return len(store.get_all_employees())
    except Exception:
        return None
    finally:
        if store is not None:
            store.close()


class AdminDashboardApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("OLPAI v1.4.0 — Quản lý & Báo cáo Chấm công")
        self.root.geometry("980x600")
        self.root.minsize(820, 480)

        self.db = AttendanceDB()
        self.current_records: List[Dict] = []
        self.current_page: int = 1
        self.total_pages: int = 1
        self.total_records: int = 0

        self._build_ui()
        self.refresh_data()

    def _build_ui(self) -> None:
        # ── Khung thống kê tổng quan ──────────────────────────────────
        stats_frame = ttk.LabelFrame(self.root, text="Thống kê tổng quan", padding=10)
        stats_frame.pack(fill=tk.X, padx=12, pady=(10, 6))

        self.lbl_total_emp = ttk.Label(stats_frame, text="Tổng NV đăng ký: --", font=("Segoe UI", 10, "bold"))
        self.lbl_checked_in = ttk.Label(stats_frame, text="Đã Check-in: --", font=("Segoe UI", 10, "bold"))
        self.lbl_not_out = ttk.Label(stats_frame, text="Chưa Check-out: --", font=("Segoe UI", 10, "bold"))
        self.lbl_checked_out = ttk.Label(stats_frame, text="Đã Check-out: --", font=("Segoe UI", 10, "bold"))

        for idx, lbl in enumerate([self.lbl_total_emp, self.lbl_checked_in, self.lbl_not_out, self.lbl_checked_out]):
            lbl.grid(row=0, column=idx, padx=18, pady=4, sticky="w")

        # ── Thanh tìm kiếm & lọc ngày ─────────────────────────────────
        filter_frame = ttk.LabelFrame(self.root, text="Tìm kiếm & Lọc báo cáo", padding=10)
        filter_frame.pack(fill=tk.X, padx=12, pady=6)

        ttk.Label(filter_frame, text="Tìm (Mã NV / Tên):").grid(row=0, column=0, padx=4, sticky="w")
        self.var_search = tk.StringVar()
        ttk.Entry(filter_frame, textvariable=self.var_search, width=22).grid(row=0, column=1, padx=4)

        today = _today_vn()
        ttk.Label(filter_frame, text="Từ ngày (YYYY-MM-DD):").grid(row=0, column=2, padx=4, sticky="w")
        self.var_start = tk.StringVar(value=today)
        ttk.Entry(filter_frame, textvariable=self.var_start, width=12).grid(row=0, column=3, padx=4)

        ttk.Label(filter_frame, text="Đến ngày:").grid(row=0, column=4, padx=4, sticky="w")
        self.var_end = tk.StringVar(value=today)
        ttk.Entry(filter_frame, textvariable=self.var_end, width=12).grid(row=0, column=5, padx=4)

        ttk.Button(filter_frame, text="Lọc", command=self.apply_filters).grid(row=0, column=6, padx=6)
        ttk.Button(filter_frame, text="Hôm nay", command=self.reset_today).grid(row=0, column=7, padx=4)
        ttk.Button(filter_frame, text="Xuất CSV", command=self.export_csv).grid(row=0, column=8, padx=6)

        # ── Bảng dữ liệu chấm công ────────────────────────────────────
        table_frame = ttk.Frame(self.root, padding=(12, 6, 12, 12))
        table_frame.pack(fill=tk.BOTH, expand=True)

        columns = ("date", "employee_id", "full_name", "check_in", "check_out", "duration", "note")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings")

        headers = {
            "date": ("Ngày", 100),
            "employee_id": ("Mã NV", 95),
            "full_name": ("Họ và tên", 210),
            "check_in": ("Check-in (GMT+7)", 120),
            "check_out": ("Check-out (GMT+7)", 130),
            "duration": ("Thời gian làm", 110),
            "note": ("Ghi chú", 160),
        }
        for col, (title, width) in headers.items():
            self.tree.heading(col, text=title)
            self.tree.column(col, width=width, anchor="center" if col != "full_name" else "w")

        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

        # ── Thanh phân trang ──────────────────────────────────────────
        page_frame = ttk.Frame(self.root, padding=(12, 0, 12, 10))
        page_frame.pack(fill=tk.X)

        self.btn_prev = ttk.Button(page_frame, text="◀ Trang trước", command=self.prev_page)
        self.btn_prev.pack(side=tk.LEFT)

        self.lbl_page = ttk.Label(page_frame, text="Trang 1 / 1 (Tổng: 0)")
        self.lbl_page.pack(side=tk.LEFT, padx=14)

        self.btn_next = ttk.Button(page_frame, text="Trang sau ▶", command=self.next_page)
        self.btn_next.pack(side=tk.LEFT)

    def apply_filters(self) -> None:
        self.current_page = 1
        self.refresh_data()

    def prev_page(self) -> None:
        if self.current_page > 1:
            self.current_page -= 1
            self.refresh_data()

    def next_page(self) -> None:
        if self.current_page < self.total_pages:
            self.current_page += 1
            self.refresh_data()

    def reset_today(self) -> None:
        today = _today_vn()
        self.var_search.set("")
        self.var_start.set(today)
        self.var_end.set(today)
        self.current_page = 1
        self.refresh_data()

    def refresh_data(self) -> None:
        start_d = self.var_start.get().strip() or None
        end_d = self.var_end.get().strip() or None
        search_q = self.var_search.get().strip() or None

        self.total_records = self.db.count_records(
            start_date=start_d,
            end_date=end_d,
            search=search_q,
        )
        self.total_pages = max(1, math.ceil(self.total_records / PAGE_SIZE))
        if self.current_page > self.total_pages:
            self.current_page = self.total_pages

        offset = (self.current_page - 1) * PAGE_SIZE
        self.current_records = self.db.query_records(
            start_date=start_d,
            end_date=end_d,
            search=search_q,
            limit=PAGE_SIZE,
            offset=offset,
        )

        # Cập nhật bảng
        for item in self.tree.get_children():
            self.tree.delete(item)

        for r in self.current_records:
            co = r.get("check_out_vn") or "Chưa ra"
            dur = r.get("work_duration") if r.get("check_out_vn") else "--"
            self.tree.insert(
                "",
                tk.END,
                values=(
                    r.get("date") or "",
                    r.get("employee_id") or "",
                    r.get("full_name") or "",
                    r.get("check_in_vn") or "--",
                    co,
                    dur,
                    r.get("note") or "",
                ),
            )

        self.lbl_page.config(text=f"Trang {self.current_page} / {self.total_pages} (Tổng: {self.total_records})")
        self.btn_prev.config(state=tk.NORMAL if self.current_page > 1 else tk.DISABLED)
        self.btn_next.config(state=tk.NORMAL if self.current_page < self.total_pages else tk.DISABLED)

        # Cập nhật thống kê theo ngày kết thúc (hoặc hôm nay)
        target_day = end_d or _today_vn()
        stats = self.db.get_dashboard_stats(target_day)
        total_emp = get_registered_employee_count()
        emp_text = f"Tổng NV đăng ký: {total_emp}" if total_emp is not None else "Tổng NV đăng ký: Không khả dụng"

        self.lbl_total_emp.config(text=emp_text)
        self.lbl_checked_in.config(text=f"Đã Check-in ({stats['date']}): {stats['checked_in']}")
        self.lbl_not_out.config(text=f"Chưa Check-out: {stats['not_checked_out']}")
        self.lbl_checked_out.config(text=f"Đã Check-out: {stats['checked_out']}")

    def export_csv(self) -> None:
        start_d = self.var_start.get().strip() or None
        end_d = self.var_end.get().strip() or None
        search_q = self.var_search.get().strip() or None

        all_matching = self.db.query_records(
            start_date=start_d,
            end_date=end_d,
            search=search_q,
            limit=None,
        )

        default_name = f"attendance_report_{start_d or _today_vn()}.csv"
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile=default_name,
            title="Lưu báo cáo chấm công",
        )
        if not path:
            return

        if self.db.export_csv(all_matching, path):
            messagebox.showinfo("Thành công", f"Đã xuất {len(all_matching)} bản ghi ra:\n{path}")
        else:
            messagebox.showerror("Lỗi", "Không thể xuất file CSV.")


def main() -> None:
    root = tk.Tk()
    AdminDashboardApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
