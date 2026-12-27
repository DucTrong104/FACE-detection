"""
Kiểm thử tích hợp thiết bị ↔ máy chủ trung tâm trên PostgreSQL thật.

Cần: CENTRAL_TEST_DSN=postgresql://central:central@127.0.0.1:5433/central
Không có biến này thì tự bỏ qua; CENTRAL_TEST_REQUIRED=1 biến bỏ qua thành lỗi (dùng trên CI).
"""

import base64
import os
import sys
import tempfile
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
for p in (BASE_DIR, BASE_DIR / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import core.attendance_db as attendance_db
from application.services.sync_client import CentralClient, SyncConfigError, SyncUnavailable
from application.services.sync_service import SyncService
from core.attendance_db import TZ_VN, AttendanceDB
from core.config import config
from core.pipeline import FaceRecognitionPipeline
from core.vector_store import VectorStore

DSN = os.getenv("CENTRAL_TEST_DSN", "")
REQUIRED = os.getenv("CENTRAL_TEST_REQUIRED") == "1"


def face(seed: int, sample: int = 0) -> np.ndarray:
    base = np.random.default_rng(seed).normal(size=512)
    v = base / np.linalg.norm(base) + 0.01 * np.random.default_rng(1000 * seed + sample).normal(size=512)
    return (v / np.linalg.norm(v)).astype(np.float32)


def at(text: str) -> datetime:
    return datetime.strptime(f"2026-12-{text}", "%Y-%m-%d %H:%M").replace(tzinfo=TZ_VN)


class Device:
    """Một máy chấm công: SQLite + Qdrant riêng, dùng đúng mã chạy thật."""

    def __init__(self, central, device_id: str, root: str, scopes=None):
        self.id = device_id
        self.token = central.service.create_device(device_id, **({"scopes": scopes} if scopes else {}))
        self.db = AttendanceDB(str(Path(root) / f"{device_id}.db"), sync_enabled=True)
        self.vectors = VectorStore()
        self.vectors.initialize()
        self.pipeline = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)
        self.pipeline._initialized = True
        self.pipeline.detector, self.pipeline.recognizer, self.pipeline.store = MagicMock(), MagicMock(), self.vectors
        self.client = CentralClient(central.url, self.token)
        self.service = SyncService(self.db, self.vectors, self.client)

    def register(self, employee_id, name, seed, **kw):
        ok, msg = self.pipeline.register_employee(
            employee_id, name, [], embeddings=[face(seed, i) for i in range(3)], **kw
        )
        assert ok, msg

    def delete(self, employee_id):
        self.service.request_disable(employee_id)
        self.pipeline.delete_employee_data(employee_id)

    def sees(self, seed):
        best, _ = self.vectors.match_with_status(face(seed, 9))
        return best.employee_id if best else None

    def record(self, employee_id, mode, when):
        meta = self.vectors.get_employee_meta(employee_id) or {}
        with patch.object(attendance_db, "_now_utc", return_value=at(when)):
            return self.db.record(employee_id, employee_id, mode, employee_uuid=meta.get("employee_uuid"))["action"]

    def sync(self):
        return self.service.run_once()

    def rows(self):
        return sorted(
            (r["employee_id"], r["date"], r["check_in_vn"], r["check_out_vn"], r["work_seconds"])
            for r in self.db.query_records()
        )

    def close(self):
        self.service.close()
        self.vectors.close()


@unittest.skipUnless(DSN or REQUIRED, "đặt CENTRAL_TEST_DSN để chạy với PostgreSQL thật")
class TestCentralSync(unittest.TestCase):
    def setUp(self):
        from central_harness import CentralHarness

        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.patches = [
            patch.object(config, "QDRANT_MODE", "memory"),
            patch.object(config, "DATA_DIR", self.tmp.name),
        ]
        for p in self.patches:
            p.start()
        self.central = CentralHarness(DSN)
        self.central.start()
        self.devices = []

    def tearDown(self):
        for d in self.devices:
            d.close()
        self.central.destroy()
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def device(self, device_id, **kw) -> Device:
        d = Device(self.central, device_id, self.tmp.name, **kw)
        self.devices.append(d)
        return d

    def sync_all(self, rounds=2):
        for _ in range(rounds):
            for d in self.devices:
                d.sync()

    # ---------------------------------------------------------------- khuôn mặt
    def test_enrollment_reaches_other_devices(self):
        a, b = self.device("A1"), self.device("B1")
        a.register("EMP001", "Nguyễn Đức Duy", 1)
        self.assertIsNone(b.sees(1))
        self.sync_all()
        self.assertEqual((a.sees(1), b.sees(1)), ("EMP001", "EMP001"))
        self.assertEqual(b.vectors.get_employee_meta("EMP001")["full_name"], "Nguyễn Đức Duy")
        self.assertEqual(b.sync()["applied"], 0)

    def test_offline_enrollment_is_counted_as_pending(self):
        a = self.device("A1")
        a.sync()
        self.central.stop()
        a.register("EMP001", "Nguyen A", 1)
        for _ in range(2):
            with self.assertRaises(SyncUnavailable):
                a.sync()
        self.assertEqual(a.service.store.counts()["pending_registrations"], 1)

    def test_replaced_face_replaces_everywhere_and_stale_replace_is_reverted(self):
        a, b = self.device("A1"), self.device("B1")
        a.register("EMP001", "Nguyen A", 1)
        self.sync_all()
        a.register("EMP001", "Nguyen A", 2, replace_existing=True)
        b.register("EMP001", "Nguyen A", 3, replace_existing=True)
        self.sync_all()
        for d in (a, b):
            self.assertEqual((d.sees(1), d.sees(2), d.sees(3)), (None, "EMP001", None))
        self.assertEqual(self.central.service.index.count(), 3)

    def test_same_face_under_two_codes_is_rejected_and_locked(self):
        a, b = self.device("A1"), self.device("B1")
        a.register("EMP001", "Nguyen A", 1)
        b.register("EMP999", "Nguyen A", 1)
        self.assertEqual(b.sees(1), "EMP999")
        a.sync()
        b.record("EMP999", "check_in", "25 08:00")
        b.sync()
        self.assertEqual(b.sees(1), "EMP001")
        rejected = [e for e in b.service.store.employees() if e["status"] == "rejected"]
        self.assertIn("trùng", rejected[0]["reason"])
        self.assertEqual(b.service.store.counts()["rejected_attendance"], 1)
        b.register("EMP999", "Tran B", 5)  # mã bị khóa dùng lại được cho người khác
        self.sync_all()
        self.assertEqual(a.sees(5), "EMP999")
        self.assertEqual(b.service.store.counts()["rejected_registrations"], 0)

    def test_same_code_for_two_people_keeps_first(self):
        a, b = self.device("A1"), self.device("B1")
        a.register("EMP001", "Nguyen A", 1)
        b.register("EMP001", "Tran B", 2)
        b.record("EMP001", "check_in", "25 08:00")
        self.sync_all()
        self.assertEqual((b.sees(1), b.sees(2)), ("EMP001", None))
        self.assertEqual(self.central.query("SELECT count(*) FROM attendance_events")[0][0], 0)

    def test_same_person_already_registered_everywhere_is_merged(self):
        a, b = self.device("A1"), self.device("B1")
        for d in (a, b):
            d.register("EMP001", "Nguyen A", 1)
            d.record("EMP001", "check_in" if d is a else "check_in", "24 08:00" if d is a else "25 08:00")
        self.sync_all()
        self.assertEqual(self.central.query("SELECT count(*) FROM employees")[0][0], 1)
        self.assertEqual(self.central.query("SELECT count(*) FROM attendance_events")[0][0], 2)
        self.assertEqual(a.rows(), b.rows())
        self.assertEqual(b.service.store.counts()["rejected_registrations"], 0)

    def test_concurrent_enrollment_of_same_face_approves_exactly_one(self):
        devices = [self.device(f"D{i}") for i in range(6)]
        for i, d in enumerate(devices):
            d.register(f"CODE{i}", "Nguyen A", 1)
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(lambda d: d.sync(), devices))
        self.assertEqual(self.central.query("SELECT count(*) FROM employees")[0][0], 1)
        self.sync_all()
        self.assertEqual(len({d.sees(1) for d in devices}), 1)

    def test_disable_removes_face_everywhere_but_keeps_history(self):
        from central.service import SCOPES

        a, b = self.device("A1", scopes=SCOPES), self.device("B1")
        a.register("EMP001", "Nguyen A", 1)
        a.record("EMP001", "check_in", "25 08:00")
        self.sync_all()
        a.delete("EMP001")
        self.sync_all()
        self.assertEqual((a.sees(1), b.sees(1)), (None, None))
        self.assertEqual(self.central.query("SELECT count(*) FROM face_embeddings")[0][0], 0)
        self.assertEqual(self.central.service.index.count(), 0)
        self.assertEqual(len(b.rows()), 1)
        a.register("EMP001", "Nguyen A", 1)  # tuyển lại
        self.sync_all()
        self.assertEqual(b.sees(1), "EMP001")

    def test_disable_without_permission_is_restored(self):
        a, b = self.device("A1"), self.device("B1")
        a.register("EMP001", "Nguyen A", 1)
        self.sync_all()
        b.delete("EMP001")
        self.assertIsNone(b.sees(1))
        self.assertIn("manage", b.sync()["errors"][0])
        self.assertEqual((a.sees(1), b.sees(1)), ("EMP001", "EMP001"))

    def test_lost_local_vectors_are_downloaded_again(self):
        a = self.device("A1")
        a.register("EMP001", "Nguyen A", 1)
        a.sync()
        a.pipeline.delete_employee_data("EMP001")  # hỏng/đổi kho Qdrant, không phải lệnh xóa nhân viên
        a.sync()
        self.assertEqual(a.sees(1), "EMP001")

    # ---------------------------------------------------------------- chấm công
    def test_check_in_on_a_check_out_on_b(self):
        a, b, c = self.device("A1"), self.device("B1"), self.device("C1")
        a.register("EMP001", "Nguyen A", 1)
        self.sync_all()
        self.assertEqual(a.record("EMP001", "check_in", "25 08:00"), "check_in")
        self.sync_all()
        self.assertEqual(b.record("EMP001", "check_out", "25 17:00"), "check_out")
        self.sync_all()
        self.assertEqual(a.rows(), [("EMP001", "2026-12-25", "08:00:00", "17:00:00", 9 * 3600)])
        self.assertEqual(a.rows(), b.rows())
        self.assertEqual(a.rows(), c.rows())

    def test_two_offline_devices_agree_after_reconnect(self):
        a, b = self.device("A1"), self.device("B1")
        a.register("EMP001", "Nguyen A", 1)
        self.sync_all()
        for d, t_in, t_out in ((a, "25 08:05", "25 17:00"), (b, "25 08:00", "25 17:30")):
            self.assertEqual(d.record("EMP001", "check_in", t_in), "check_in")
            self.assertEqual(d.record("EMP001", "check_out", t_out), "check_out")
        self.sync_all()
        self.assertEqual(a.rows(), b.rows())
        worked = [r for r in a.rows() if r[4]]
        self.assertEqual(worked, [("EMP001", "2026-12-25", "08:00:00", "17:00:00", 9 * 3600)])
        self.assertEqual(self.central.query("SELECT count(*) FROM attendance_events")[0][0], 4)

    def test_device_with_different_shift_limit_is_corrected(self):
        a = self.device("A1")
        a.register("EMP001", "Nguyen A", 1)
        a.record("EMP001", "check_in", "25 17:00")
        a.sync()
        # Máy cấu hình ca dài 16 giờ, máy chủ chỉ cho 12 giờ: check-out không được máy chủ công nhận
        with patch.object(attendance_db, "OVERNIGHT_SHIFT_MAX_SEC", 16 * 3600):
            self.assertEqual(a.record("EMP001", "check_out", "26 07:00"), "check_out")
        a.sync()
        self.assertEqual(self.central.query("SELECT status FROM attendance_sessions"), [("OPEN",)])
        self.assertEqual([(r[3], r[4]) for r in a.rows()], [(None, 0)])

    def test_lost_response_does_not_duplicate(self):
        a = self.device("A1")
        a.register("EMP001", "Nguyen A", 1)
        real_call = a.client._call

        def lose_reply(method, path, **kw):
            real_call(method, path, **kw)
            raise SyncUnavailable("mất phản hồi")

        with patch.object(a.client, "_call", side_effect=lambda m, p, **k: (
            lose_reply(m, p, **k) if p.endswith("/registrations") else real_call(m, p, **k)
        )), self.assertRaises(SyncUnavailable):
            a.sync()
        a.sync()
        self.assertEqual(self.central.query("SELECT version FROM employees"), [(1,)])

        a.record("EMP001", "check_in", "25 08:00")
        with patch.object(a.client, "_call", side_effect=lambda m, p, **k: (
            lose_reply(m, p, **k) if p.endswith("/batch") else real_call(m, p, **k)
        )), self.assertRaises(SyncUnavailable):
            a.sync()
        self.assertEqual(a.service.store.counts()["pending_attendance"], 1)
        a.sync()
        self.assertEqual(self.central.query("SELECT count(*) FROM attendance_events")[0][0], 1)
        self.assertEqual(a.service.store.counts()["pending_attendance"], 0)

    def test_crash_while_applying_is_resumed(self):
        a, b = self.device("A1"), self.device("B1")
        a.register("EMP001", "Nguyen A", 1)
        a.sync()
        with patch.object(b.vectors, "upsert_employee_meta", side_effect=RuntimeError("mất điện")):
            with self.assertRaises(RuntimeError):
                b.sync()
        self.assertEqual(b.service.cursor, 0)
        b.sync()
        self.assertEqual(b.sees(1), "EMP001")
        self.assertEqual(len(b.vectors.get_all_employee_points_raw("EMP001")), 3)

    def test_bad_event_does_not_block_the_batch(self):
        a = self.device("A1")
        a.register("EMP001", "Nguyen A", 1)
        a.sync()
        a.record("GHOST", "check_in", "25 07:00")
        a.record("EMP001", "check_in", "25 08:00")
        a.sync()
        counts = a.service.store.counts()
        self.assertEqual((counts["pending_attendance"], counts["rejected_attendance"]), (0, 1))
        self.assertEqual(self.central.query("SELECT count(*) FROM attendance_events")[0][0], 1)

    # ---------------------------------------------------------------- bảo mật & vận hành
    def test_auth_scope_and_revocation(self):
        a = self.device("A1")
        for token in ("", "A1.sai", "khongco.x"):
            r = requests.get(f"{self.central.url}/api/v1/changes", headers={"Authorization": f"Bearer {token}"})
            self.assertEqual(r.status_code, 401)
        r = requests.get(f"{self.central.url}/api/v1/overview", headers={"Authorization": f"Bearer {a.token}"})
        self.assertEqual((r.status_code, r.json()["error_code"]), (403, "SCOPE_REQUIRED"))
        secret = a.token.split(".", 1)[1]
        self.assertNotIn(secret, str(self.central.query("SELECT * FROM devices")))
        a.sync()
        self.central.service.revoke_device("A1")
        with self.assertRaises(SyncConfigError):
            a.sync()

    def test_rejects_malformed_embeddings(self):
        a = self.device("A1")
        body = {
            "request_id": str(uuid.uuid4()), "employee_uuid": str(uuid.uuid4()), "employee_id": "E1",
            "full_name": "Nguyen A", "base_version": 0, "generation_id": str(uuid.uuid4()),
            "model_version": "buffalo_l",
        }
        nan = np.full(512, np.nan, dtype="<f4").tobytes()
        for bad in ([], ["@@"], [base64.b64encode(b"abc").decode()], [base64.b64encode(nan).decode()]):
            r = requests.post(
                f"{self.central.url}/api/v1/registrations", json={**body, "embeddings": bad},
                headers={"Authorization": f"Bearer {a.token}"},
            )
            self.assertEqual((r.status_code, r.json()["error_code"]), (422, "INVALID_EMBEDDINGS"))

    def test_model_mismatch_stops_without_locking_anyone(self):
        a = self.device("A1")
        a.register("EMP001", "Nguyen A", 1)
        with patch.object(config, "INSIGHTFACE_MODEL", "buffalo_s"), self.assertRaises(SyncConfigError):
            a.sync()
        self.assertEqual(a.sees(1), "EMP001")

    def test_clock_skew_is_flagged_and_original_time_kept(self):
        a = self.device("A1")
        a.register("EMP001", "Nguyen A", 1)
        a.sync()
        a.record("EMP001", "check_in", "25 08:00")
        wrong = (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat()
        with patch.object(a.client, "_now", return_value=wrong):
            a.sync()
        reason, occurred = self.central.query("SELECT review_reason, occurred_at FROM attendance_events")[0]
        self.assertEqual((reason, occurred), ("CLOCK_SKEW", at("25 08:00")))

    def test_restart_and_overview(self):
        a, b = self.device("A1"), self.device("B1")
        a.register("EMP001", "Nguyen A", 1)
        a.sync()
        self.central.stop()
        with self.assertRaises(SyncUnavailable):
            b.sync()
        self.central.start()  # Qdrant "memory" bị mất → chỉ mục được dựng lại từ PostgreSQL
        self.assertEqual(self.central.service.index.count(), 3)
        view = self.central.service.overview()
        self.assertEqual((view["employees"][0]["synced_devices"], view["pull_devices"]), (1, 2))
        b.sync()
        view = self.central.service.overview()
        self.assertEqual(view["employees"][0]["synced_devices"], 2)
        self.assertEqual([d["behind"] for d in view["devices"]], [0, 0])

    def test_other_server_is_refused_until_reset(self):
        from central_harness import CentralHarness

        a = self.device("A1")
        a.register("EMP001", "Nguyen A", 1)
        a.sync()
        other = CentralHarness(DSN)
        other.start()
        try:
            token = other.service.create_device("A1")
            svc = SyncService(a.db, a.vectors, CentralClient(other.url, token))
            with self.assertRaises(SyncConfigError):
                svc.run_once()
            svc.reset_server()
            svc.run_once()
            self.assertEqual(other.query("SELECT employee_id FROM employees"), [("EMP001",)])
            svc.close()
        finally:
            other.destroy()

    def test_migration_of_existing_data(self):
        sys.path.insert(0, str(BASE_DIR / "scripts"))
        from migrate_to_central import migrate

        a, b = self.device("A1"), self.device("B1")
        a.db.sync_enabled = False
        a.register("EMP001", "Nguyen A", 1)
        a.vectors.add_embedding("EMP002", "Tran Cu", face(2))  # dữ liệu kiểu cũ, chưa có UUID
        for emp, mode, when in (
            ("EMP001", "check_in", "20 08:00"), ("EMP001", "check_out", "20 17:00"),
            ("EMP002", "check_in", "21 22:00"), ("EMP002", "check_out", "22 05:00"),
            ("EMP001", "check_in", "23 08:00"), ("EMP001", "check_in", "24 08:00"),
            ("GONE", "check_in", "20 09:00"),
        ):
            a.record(emp, mode, when)
        before = a.rows()
        a.db.sync_enabled = True
        res = migrate(a.db, a.vectors, a.service)
        self.assertEqual((res["moved"], res["skipped"]), (4, {"GONE": 1}))
        self.assertEqual(a.rows(), before)
        self.assertEqual(migrate(a.db, a.vectors, a.service)["moved"], 0)
        b.sync()
        self.assertEqual(b.rows(), [r for r in before if r[0] != "GONE"])
        self.assertEqual((b.sees(1), b.sees(2)), ("EMP001", "EMP002"))


if __name__ == "__main__":
    unittest.main()
