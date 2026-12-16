"""
Unit tests cho OLPAI v1.3.0 — Attendance Logic & SQLite Data Integrity.

Chạy từ thư mục face_recognition_pipeline:
    python -m unittest core/test_attendance.py -v
"""

import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.attendance_db import TZ_VN, AttendanceDB


class TestAttendanceDB(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp_dir.name) / "test_attendance.db")
        self.db = AttendanceDB(self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_valid_check_in_and_check_out(self):
        t_in = datetime(2026, 12, 14, 8, 0, 0, tzinfo=TZ_VN)
        t_out = datetime(2026, 12, 14, 17, 30, 0, tzinfo=TZ_VN)

        with patch("core.attendance_db._now_utc", return_value=t_in.astimezone()):
            res_in = self.db.check_in("EMP001", "Nguyen Van A")
        self.assertEqual(res_in["action"], "check_in")
        self.assertEqual(res_in["check_in_vn"], "08:00:00")

        with patch("core.attendance_db._now_utc", return_value=t_out.astimezone()):
            res_out = self.db.check_out("EMP001", "Nguyen Van A")
        self.assertEqual(res_out["action"], "check_out")
        self.assertEqual(res_out["check_out_vn"], "17:30:00")
        self.assertEqual(res_out["work_seconds"], 9 * 3600 + 30 * 60)

    def test_prevent_duplicate_check_in(self):
        t_in = datetime(2026, 12, 14, 8, 0, 0, tzinfo=TZ_VN)
        with patch("core.attendance_db._now_utc", return_value=t_in.astimezone()):
            r1 = self.db.check_in("EMP001", "Nguyen Van A")
            r2 = self.db.check_in("EMP001", "Nguyen Van A")

        self.assertEqual(r1["action"], "check_in")
        self.assertEqual(r2["action"], "rejected")
        self.assertEqual(r2["message"], "Bạn chưa checkout phiên làm việc trước")

    def test_prevent_check_out_without_check_in(self):
        t_out = datetime(2026, 12, 14, 17, 0, 0, tzinfo=TZ_VN)
        with patch("core.attendance_db._now_utc", return_value=t_out.astimezone()):
            r = self.db.check_out("EMP999", "Unknown User")

        self.assertEqual(r["action"], "rejected")
        self.assertEqual(r["message"], "Bạn chưa checkin phiên làm việc")

    def test_repeated_recognition_ignored_within_interval(self):
        t1 = datetime(2026, 12, 14, 8, 0, 0, tzinfo=TZ_VN)
        t2 = t1 + timedelta(seconds=10)

        with patch("core.attendance_db._now_utc", return_value=t1.astimezone()):
            r1 = self.db.record("EMP002", "Tran Thi B")
        with patch("core.attendance_db._now_utc", return_value=t2.astimezone()):
            r2 = self.db.record("EMP002", "Tran Thi B")

        self.assertEqual(r1["action"], "check_in")
        self.assertEqual(r2["action"], "rejected")

    def test_database_transaction_error_handled_safely(self):
        with patch.object(self.db, "_transaction", side_effect=sqlite3.OperationalError("database is locked")):
            res = self.db.record("EMP003", "Le Van C")

        self.assertEqual(res["action"], "error")


if __name__ == "__main__":
    unittest.main()
