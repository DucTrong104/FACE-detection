"""Quy tắc gộp chấm công liên máy và schema outbox (không cần PostgreSQL)."""

import random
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

import core.attendance_db as attendance_db
from application.services.sync_client import CentralClient, SyncConfigError, SyncUnavailable
from application.workers.sync_worker import MAX_BACKOFF_SEC, backoff_delay
from central.sessions import Event, build_sessions
from core.attendance_db import TZ_VN, AttendanceDB
from core.sync_store import SyncStore

SHIFT = timedelta(hours=12)


def at(text: str) -> datetime:
    return datetime.strptime(f"2026-12-{text}", "%Y-%m-%d %H:%M").replace(tzinfo=TZ_VN)


def ev(eid: str, kind: str, when: str, device: str = "A") -> Event:
    return Event(eid, "check_in" if kind == "in" else "check_out", at(when), device)


def summary(events):
    sessions, outcomes = build_sessions(events, SHIFT)
    return [(s.session_uid, s.status, s.work_seconds) for s in sessions], outcomes


class TestSessionRules(unittest.TestCase):
    def test_in_on_one_device_out_on_another(self):
        sessions, _ = build_sessions([ev("1", "in", "25 08:00", "A"), ev("2", "out", "25 17:00", "B")], SHIFT)
        self.assertEqual((sessions[0].status, sessions[0].work_seconds), ("CLOSED", 9 * 3600))
        self.assertEqual((sessions[0].in_device, sessions[0].out_device), ("A", "B"))

    def test_double_check_in_and_double_check_out_keep_earliest(self):
        rows, outcomes = summary([
            ev("1", "in", "25 08:00", "A"), ev("2", "in", "25 08:03", "B"),
            ev("3", "out", "25 17:00", "A"), ev("4", "out", "25 17:20", "B"),
        ])
        self.assertEqual(rows, [("1", "CLOSED", 9 * 3600), ("2", "DUPLICATE", 0)])
        self.assertEqual(outcomes["2"], "DUPLICATE_CHECK_IN")
        self.assertEqual(outcomes["4"], "DUPLICATE_CHECK_OUT")

    def test_night_shift_forgotten_check_out_and_orphan(self):
        rows, outcomes = summary([ev("0", "out", "23 09:00"), ev("1", "in", "23 22:00"), ev("2", "out", "24 06:00")])
        self.assertEqual(rows, [("1", "CLOSED", 8 * 3600)])
        self.assertEqual(outcomes["0"], "ORPHAN_CHECK_OUT")
        rows, _ = summary([ev("1", "in", "24 17:30"), ev("2", "in", "25 08:00")])
        self.assertEqual([r[1] for r in rows], ["AUTO_CLOSED", "OPEN"])

    def test_result_does_not_depend_on_arrival_order(self):
        rng = random.Random(7)
        for _ in range(100):
            events = [
                Event(str(i), rng.choice(["check_in", "check_out"]), at("20 08:00") + timedelta(minutes=rng.randrange(6000)),
                      rng.choice("ABC"))
                for i in range(12)
            ]
            expected = summary(events)
            rng.shuffle(events)
            self.assertEqual(summary(events), expected)


class TestDeviceOutbox(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.path = str(Path(self.tmp.name) / "a.db")

    def tearDown(self):
        self.tmp.cleanup()

    def _record(self, db, when, mode):
        with patch.object(attendance_db, "_now_utc", return_value=at(when)):
            return db.record("E1", "Đức Duy", mode, employee_uuid="u1")["action"]

    def test_outbox_written_with_attendance_and_only_when_accepted(self):
        db = AttendanceDB(self.path, sync_enabled=True)
        self.assertEqual(self._record(db, "25 08:00", "check_in"), "check_in")
        self.assertEqual(self._record(db, "25 08:10", "check_in"), "rejected")
        self.assertEqual(self._record(db, "25 17:00", "check_out"), "check_out")
        events = SyncStore(db).pending_events(10)
        self.assertEqual([e["event_type"] for e in events], ["check_in", "check_out"])
        self.assertEqual(datetime.fromisoformat(events[1]["occurred_at"]), at("25 17:00"))

    def test_outbox_failure_rolls_back_attendance(self):
        db = AttendanceDB(self.path, sync_enabled=True)
        with patch.object(AttendanceDB, "_enqueue_event", side_effect=sqlite3.OperationalError("disk full")):
            self.assertEqual(self._record(db, "25 08:00", "check_in"), "error")
        self.assertEqual(db.count_records(), 0)

    def test_sync_disabled_leaves_outbox_empty_and_open_session_is_sent_later(self):
        self._record(AttendanceDB(self.path, sync_enabled=False), "25 08:00", "check_in")
        db = AttendanceDB(self.path, sync_enabled=True)
        store = SyncStore(db)
        self.assertEqual(store.pending_events(10), [])
        self._record(db, "25 17:00", "check_out")
        self.assertEqual([e["event_type"] for e in store.pending_events(10)], ["check_in", "check_out"])

    def test_old_database_is_upgraded_in_place(self):
        conn = sqlite3.connect(self.path)
        conn.execute(
            "CREATE TABLE attendance (id INTEGER PRIMARY KEY AUTOINCREMENT, employee_id TEXT NOT NULL, "
            "full_name TEXT NOT NULL, check_in TEXT, check_out TEXT, work_seconds INTEGER DEFAULT 0, "
            "date TEXT NOT NULL, note TEXT DEFAULT '')"
        )
        conn.execute("INSERT INTO attendance (employee_id, full_name, check_in, check_out, date) "
                     "VALUES ('E1', 'Đức Duy', '08:00:00', '17:00:00', '2026-12-01')")
        conn.commit()
        conn.close()
        db = AttendanceDB(self.path, sync_enabled=True)
        self.assertEqual(db.count_records(search="duc"), 1)
        self.assertEqual(len(SyncStore(db).history_to_migrate()), 1)

    def test_session_from_server_waits_for_unsent_local_event(self):
        db = AttendanceDB(self.path, sync_enabled=True)
        store = SyncStore(db)
        self._record(db, "25 08:00", "check_in")
        session = {
            "session_uid": "s-remote", "employee_uuid": "u1", "employee_id": "E1", "full_name": "Đức Duy",
            "work_date": "2026-12-25", "check_in": at("25 07:55").isoformat(), "check_out": None,
            "work_seconds": 0, "status": "OPEN", "in_device": "B", "out_device": None,
        }
        self.assertFalse(store.apply_session(session))
        store.complete_events(e["event_id"] for e in store.pending_events(10))
        self.assertTrue(store.apply_session(session))
        self.assertEqual(self._record(db, "25 17:00", "check_out"), "check_out")


class TestClientSafety(unittest.TestCase):
    def test_refuses_plain_http_to_other_machines(self):
        with self.assertRaises(SyncConfigError):
            CentralClient("http://192.168.1.10:8000", "t")
        CentralClient("http://127.0.0.1:8000", "t").close()
        CentralClient("https://192.168.1.10", "t").close()

    def test_unreachable_server_is_retryable(self):
        with self.assertRaises(SyncUnavailable):
            CentralClient("http://127.0.0.1:9", "t", timeout=1).info()

    def test_backoff_grows_and_is_capped(self):
        delays = [backoff_delay(n, 10, 1.0) for n in range(1, 9)]
        self.assertEqual(delays[:3], [20, 40, 80])
        self.assertEqual(delays[-1], MAX_BACKOFF_SEC)


if __name__ == "__main__":
    unittest.main()
