"""
Unit tests cho OLPAI v1.4.0 — Admin Dashboard & Attendance Reports.

Chạy từ thư mục face_recognition_pipeline:
    python -m unittest core/test_dashboard.py -v
"""

import csv
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.attendance_db import TZ_VN, AttendanceDB
from scripts.admin_dashboard import get_registered_employee_count


class TestDashboardAndReports(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = str(Path(self.tmp_dir.name) / "test_dash.db")
        self.db = AttendanceDB(self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_empty_database_stats_and_export(self):
        stats = self.db.get_dashboard_stats("2026-12-14")
        self.assertEqual(stats["checked_in"], 0)
        self.assertEqual(stats["not_checked_out"], 0)
        self.assertEqual(stats["checked_out"], 0)

        records = self.db.query_records()
        self.assertEqual(records, [])

        out_csv = str(Path(self.tmp_dir.name) / "empty.csv")
        self.assertTrue(self.db.export_csv(records, out_csv))
        with open(out_csv, "r", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        self.assertEqual(len(rows), 1)  # chỉ có header

    def test_stats_search_date_filter_and_export(self):
        t1_in = datetime(2026, 12, 14, 8, 0, 0, tzinfo=TZ_VN)
        t1_out = datetime(2026, 12, 14, 17, 0, 0, tzinfo=TZ_VN)
        t2_in = datetime(2026, 12, 14, 8, 15, 0, tzinfo=TZ_VN)

        with patch("core.attendance_db._now_utc", return_value=t1_in.astimezone()):
            self.db.check_in("EMP01", "Lê Đức Trọng")
        with patch("core.attendance_db._now_utc", return_value=t1_out.astimezone()):
            self.db.check_out("EMP01", "Lê Đức Trọng")
        with patch("core.attendance_db._now_utc", return_value=t2_in.astimezone()):
            self.db.check_in("EMP02", "Nguyễn Thị Hoa")

        stats = self.db.get_dashboard_stats("2026-12-14")
        self.assertEqual(stats["checked_in"], 2)
        self.assertEqual(stats["checked_out"], 1)
        self.assertEqual(stats["not_checked_out"], 1)

        # Tìm kiếm theo tên tiếng Việt
        res_search = self.db.query_records(search="trọng")
        self.assertEqual(len(res_search), 1)
        self.assertEqual(res_search[0]["employee_id"], "EMP01")

        # Lọc theo ngày không có dữ liệu
        self.assertEqual(self.db.query_records(start_date="2026-12-01", end_date="2026-12-10"), [])

        # Xuất CSV tất cả bản ghi ngày 2026-12-14
        all_recs = self.db.query_records(start_date="2026-12-14", end_date="2026-12-14")
        out_csv = str(Path(self.tmp_dir.name) / "report.csv")
        self.assertTrue(self.db.export_csv(all_recs, out_csv))

        with open(out_csv, "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2)
        by_id = {r["employee_id"]: r for r in rows}
        self.assertEqual(by_id["EMP01"]["full_name"], "Lê Đức Trọng")
        self.assertEqual(by_id["EMP02"]["check_out_vn"], "Chưa ra")

    def test_qdrant_unavailable_returns_none(self):
        with patch("scripts.admin_dashboard.VectorStore", side_effect=RuntimeError("locked")):
            self.assertIsNone(get_registered_employee_count())

    def test_csv_special_chars_and_oserror(self):
        records = [
            {
                "date": "2026-12-14",
                "employee_id": "EMP03",
                "full_name": 'Nguyễn, Văn "A"',
                "check_in_vn": "08:00:00",
                "check_out_vn": "17:00:00",
                "work_duration": "09:00:00",
                "work_seconds": 32400,
                "note": 'Ghi chú, "đặc biệt"',
            }
        ]
        out_csv = str(Path(self.tmp_dir.name) / "special.csv")
        self.assertTrue(self.db.export_csv(records, out_csv))
        with open(out_csv, "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(rows[0]["full_name"], 'Nguyễn, Văn "A"')
        self.assertEqual(rows[0]["note"], 'Ghi chú, "đặc biệt"')

        with patch("builtins.open", side_effect=OSError("disk full")):
            self.assertFalse(self.db.export_csv(records, out_csv))

    def test_pagination_boundaries_and_filtering(self):
        t_base = datetime(2026, 12, 14, 8, 0, 0, tzinfo=TZ_VN)
        for i in range(5):
            with patch("core.attendance_db._now_utc", return_value=t_base.astimezone()):
                self.db.check_in(f"EMP{i:02d}", f"User {i}")

        self.assertEqual(self.db.count_records(start_date="2026-12-14", end_date="2026-12-14"), 5)
        p1 = self.db.query_records(start_date="2026-12-14", end_date="2026-12-14", limit=2, offset=0)
        p2 = self.db.query_records(start_date="2026-12-14", end_date="2026-12-14", limit=2, offset=2)
        p3 = self.db.query_records(start_date="2026-12-14", end_date="2026-12-14", limit=2, offset=4)
        p_empty = self.db.query_records(start_date="2026-12-14", end_date="2026-12-14", limit=2, offset=10)

        self.assertEqual(len(p1), 2)
        self.assertEqual(len(p2), 2)
        self.assertEqual(len(p3), 1)
        self.assertEqual(len(p_empty), 0)


if __name__ == "__main__":
    unittest.main()
