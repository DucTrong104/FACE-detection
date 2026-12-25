"""
Unit tests cho OLPAI v1.5.3 — Multiple Daily Attendance Sessions & 5-minute Cooldown.

Chạy từ thư mục face_recognition_pipeline:
    python -m unittest core/test_v153_multiple_sessions.py -v
"""

import csv
import sqlite3
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.attendance_db import COOLDOWN_SEC, TZ_VN, AttendanceDB


class TestMultipleDailySessions(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = str(Path(self.tmp_dir.name) / "v153.db")
        self.db = AttendanceDB(self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_1_to_5_lifecycle_and_exact_messages(self):
        t0 = datetime(2026, 12, 15, 8, 0, 0, tzinfo=TZ_VN)

        # 3. CHECK_OUT khi chưa có phiên mở
        with patch("core.attendance_db._now_utc", return_value=t0.astimezone()):
            r_no_ci = self.db.check_out("EMP01", "Lê Đức Trọng")
        self.assertEqual(r_no_ci["action"], "rejected")
        self.assertEqual(r_no_ci["message"], "Bạn chưa checkin phiên làm việc")

        # 1. CHECK_IN lần đầu thành công
        with patch("core.attendance_db._now_utc", return_value=t0.astimezone()):
            r_ci1 = self.db.check_in("EMP01", "Lê Đức Trọng")
        self.assertEqual(r_ci1["action"], "check_in")

        # 2. CHECK_IN lại khi chưa CHECK_OUT
        with patch("core.attendance_db._now_utc", return_value=(t0 + timedelta(minutes=10)).astimezone()):
            r_dup_ci = self.db.check_in("EMP01", "Lê Đức Trọng")
        self.assertEqual(r_dup_ci["action"], "rejected")
        self.assertEqual(r_dup_ci["message"], "Bạn chưa checkout phiên làm việc trước")

        # 4. CHECK_OUT sau cooldown 5 phút thành công
        t1 = t0 + timedelta(minutes=6)
        with patch("core.attendance_db._now_utc", return_value=t1.astimezone()):
            r_co1 = self.db.check_out("EMP01", "Lê Đức Trọng")
        self.assertEqual(r_co1["action"], "check_out")

        # 5. CHECK_IN phiên thứ 2 sau cooldown 5 phút thành công
        t2 = t1 + timedelta(minutes=5)
        with patch("core.attendance_db._now_utc", return_value=t2.astimezone()):
            r_ci2 = self.db.check_in("EMP01", "Lê Đức Trọng")
        self.assertEqual(r_ci2["action"], "check_in")

    def test_6_and_7_multiple_and_four_sessions_per_day_and_dashboard_csv(self):
        base = datetime(2026, 12, 15, 7, 0, 0, tzinfo=TZ_VN)
        cur = base
        for _ in range(4):
            with patch("core.attendance_db._now_utc", return_value=cur.astimezone()):
                self.assertEqual(self.db.check_in("EMP01", "Lê Đức Trọng")["action"], "check_in")
            cur += timedelta(minutes=30)
            with patch("core.attendance_db._now_utc", return_value=cur.astimezone()):
                self.assertEqual(self.db.check_out("EMP01", "Lê Đức Trọng")["action"], "check_out")
            cur += timedelta(minutes=15)

        # 12. Dashboard & CSV export giữ nguyên cả 4 phiên trong 1 ngày
        recs = self.db.query_records(start_date="2026-12-15", end_date="2026-12-15")
        self.assertEqual(len(recs), 4)
        stats = self.db.get_dashboard_stats("2026-12-15")
        self.assertEqual(stats["checked_in"], 4)
        self.assertEqual(stats["checked_out"], 4)
        self.assertEqual(stats["not_checked_out"], 0)

        out_csv = str(Path(self.tmp_dir.name) / "multi.csv")
        self.assertTrue(self.db.export_csv(recs, out_csv))
        with open(out_csv, "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 4)

    def test_8_and_9_cooldown_before_and_at_exact_5_minutes(self):
        t0 = datetime(2026, 12, 15, 8, 0, 0, tzinfo=TZ_VN)
        with patch("core.attendance_db._now_utc", return_value=t0.astimezone()):
            self.assertEqual(self.db.check_in("EMP01", "User A")["action"], "check_in")

        # Trước 5 phút (4 phút 59 giây) -> từ chối
        with patch("core.attendance_db._now_utc", return_value=(t0 + timedelta(seconds=COOLDOWN_SEC - 1)).astimezone()):
            r_early = self.db.check_out("EMP01", "User A")
        self.assertEqual(r_early["action"], "rejected")
        self.assertIn("Vui lòng chờ", r_early["message"])

        # Đúng mốc 5 phút (300 giây) -> cho phép
        t_exact = t0 + timedelta(seconds=COOLDOWN_SEC)
        with patch("core.attendance_db._now_utc", return_value=t_exact.astimezone()):
            r_exact = self.db.check_out("EMP01", "User A")
        self.assertEqual(r_exact["action"], "check_out")

        # CHECK_IN lại trước 5 phút kể từ CHECK_OUT -> từ chối
        with patch("core.attendance_db._now_utc", return_value=(t_exact + timedelta(seconds=120)).astimezone()):
            r_early_ci = self.db.check_in("EMP01", "User A")
        self.assertEqual(r_early_ci["action"], "rejected")
        self.assertIn("Vui lòng chờ", r_early_ci["message"])

        # Đúng 5 phút kể từ CHECK_OUT -> cho phép
        with patch("core.attendance_db._now_utc", return_value=(t_exact + timedelta(seconds=COOLDOWN_SEC)).astimezone()):
            r_ok_ci = self.db.check_in("EMP01", "User A")
        self.assertEqual(r_ok_ci["action"], "check_in")

    def test_10_concurrent_check_in_no_duplicate_open_sessions(self):
        t0 = datetime(2026, 12, 15, 9, 0, 0, tzinfo=TZ_VN)
        results = []

        def _worker():
            with patch("core.attendance_db._now_utc", return_value=t0.astimezone()):
                results.append(self.db.check_in("EMP_CONC", "Concurrent User"))

        threads = [threading.Thread(target=_worker) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        actions = sorted(r["action"] for r in results)
        self.assertEqual(actions, ["check_in", "rejected"])
        self.assertEqual(len(self.db.query_records(search="EMP_CONC")), 1)

    def test_11_migration_preserves_historical_records(self):
        legacy_path = str(Path(self.tmp_dir.name) / "legacy.db")
        conn = sqlite3.connect(legacy_path)
        conn.execute("""
            CREATE TABLE attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_id TEXT NOT NULL,
                full_name TEXT NOT NULL,
                check_in TEXT,
                check_out TEXT,
                work_seconds INTEGER DEFAULT 0,
                date TEXT NOT NULL,
                note TEXT DEFAULT ''
            )
        """)
        conn.execute("CREATE UNIQUE INDEX idx_unique_emp_date ON attendance(employee_id, date)")
        conn.execute(
            "INSERT INTO attendance (employee_id, full_name, check_in, check_out, work_seconds, date) "
            "VALUES ('EMP_OLD', 'Old User', '08:00:00', '17:00:00', 32400, '2026-12-14')"
        )
        conn.commit()
        conn.close()

        migrated = AttendanceDB(legacy_path)
        old_rows = migrated.query_records(start_date="2026-12-14", end_date="2026-12-14")
        self.assertEqual(len(old_rows), 1)
        self.assertEqual(old_rows[0]["employee_id"], "EMP_OLD")

        # Cho phép thêm nhiều phiên trong cùng ngày 2026-12-14 sau khi migrate
        t1 = datetime(2026, 12, 14, 18, 0, 0, tzinfo=TZ_VN)
        with patch("core.attendance_db._now_utc", return_value=t1.astimezone()):
            self.assertEqual(migrated.check_in("EMP_OLD", "Old User")["action"], "check_in")
        self.assertEqual(len(migrated.query_records(start_date="2026-12-14", end_date="2026-12-14")), 2)


if __name__ == "__main__":
    unittest.main()
