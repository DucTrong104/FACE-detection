"""
Unit tests cho OLPAI v1.5.0 — Logging, Backup/Restore, và Resource Monitor.

Chạy từ thư mục face_recognition_pipeline:
    python -m unittest core/test_stability.py -v
"""

import logging
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.backup import backup_sqlite, restore_sqlite, validate_sqlite_db
from core.logging_config import setup_logging
from core.resource_monitor import get_resource_snapshot


class TestStabilityAndBackup(unittest.TestCase):
    def test_logging_and_rotation(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            log_dir = Path(tmp)
            logger = setup_logging(
                name="test_olpai_rot",
                log_dir=log_dir,
                level=logging.DEBUG,
                max_bytes=200,
                backup_count=2,
            )
            for i in range(25):
                logger.info(f"Log line {i:03d} - testing rotation")

            # Đóng handler trước khi kiểm tra file
            for h in list(logger.handlers):
                logger.removeHandler(h)
                h.close()

            log_files = list(log_dir.glob("test_olpai_rot.log*"))
            self.assertGreaterEqual(len(log_files), 2)

    def test_sqlite_backup_and_restore(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_dir = Path(tmp)
            src_db = tmp_dir / "source.db"
            conn = sqlite3.connect(str(src_db))
            conn.execute("CREATE TABLE attendance (id INTEGER PRIMARY KEY, name TEXT)")
            conn.execute("INSERT INTO attendance (name) VALUES ('Alice')")
            conn.commit()
            conn.close()

            backup_dir = tmp_dir / "backups"
            backup_file = backup_sqlite(src_db, backup_dir)
            self.assertTrue(backup_file.exists())

            # Từ chối ghi đè nếu confirm=False
            with self.assertRaises(PermissionError):
                restore_sqlite(backup_file, src_db, confirm=False)

            # Cho phép ghi đè nếu confirm=True
            self.assertTrue(restore_sqlite(backup_file, src_db, confirm=True))

            # Khôi phục vào DB mới
            new_db = tmp_dir / "restored.db"
            self.assertTrue(restore_sqlite(backup_file, new_db, confirm=False))
            validate_sqlite_db(new_db)
            rconn = sqlite3.connect(str(new_db))
            rows = rconn.execute("SELECT name FROM attendance").fetchall()
            rconn.close()
            self.assertEqual(rows, [("Alice",)])

    def test_corrupted_and_non_sqlite_backup_rejected(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_dir = Path(tmp)
            target_db = tmp_dir / "attendance.db"
            conn = sqlite3.connect(str(target_db))
            conn.execute("CREATE TABLE attendance (id INTEGER PRIMARY KEY, employee_id TEXT)")
            conn.execute("INSERT INTO attendance (employee_id) VALUES ('EMP_ORIG')")
            conn.commit()
            conn.close()

            bad_file = tmp_dir / "not_a_db.db"
            bad_file.write_text("this is not sqlite", encoding="utf-8")

            with self.assertRaises(ValueError):
                restore_sqlite(bad_file, target_db, confirm=True)

            # DB gốc vẫn nguyên vẹn
            rconn = sqlite3.connect(str(target_db))
            rows = rconn.execute("SELECT employee_id FROM attendance").fetchall()
            rconn.close()
            self.assertEqual(rows, [("EMP_ORIG",)])

    def test_repeated_logging_no_duplicate_handlers(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            log_dir = Path(tmp)
            logger = setup_logging(name="test_dup", log_dir=log_dir)
            count_1 = len(logger.handlers)
            logger = setup_logging(name="test_dup", log_dir=log_dir)
            count_2 = len(logger.handlers)
            self.assertEqual(count_1, 2)
            self.assertEqual(count_2, 2)
            for h in list(logger.handlers):
                logger.removeHandler(h)
                h.close()

    def test_resource_monitor_snapshot(self):
        snap = get_resource_snapshot()
        self.assertIn("ram_mb", snap)
        self.assertIn("cpu_count", snap)
        self.assertGreaterEqual(snap["ram_mb"], 0.0)
        self.assertGreaterEqual(snap["cpu_count"], 1.0)


if __name__ == "__main__":
    unittest.main()
