"""Kiểm thử hồi quy cho v2.1.0: chống giả mạo, đăng nhập Admin, tìm kiếm tiếng Việt, ca làm, backup, tốc độ."""

import os
import random
import shutil
import sqlite3
import sys
import tempfile
import threading
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import core.attendance_db as attendance_db
from application.resources.resource_container import ResourceContainer
from application.services.auth_service import AdminAuthService
from application.services.employee_service import EmployeeService
from application.services.recognition_service import RecognitionService
from core.antispoof import AntiSpoofDetector, crop_with_context
from core.attendance_db import TZ_VN, AttendanceDB
from core.backup import backup_sqlite, restore_sqlite
from core.config import config
from core.face_detector import DetectedFace, FaceDetectionError, FaceDetector
from core.face_quality import count_identity_groups, face_sharpness
from core.liveness import ChallengeType, LivenessChallenge
from core.pipeline import FaceRecognitionPipeline
from core.vector_store import VectorStore

BBOX = np.array([100.0, 100.0, 300.0, 300.0])


def _unit(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


def _near(vec: np.ndarray, seed: int, noise: float = 0.01) -> np.ndarray:
    v = vec + noise * np.random.default_rng(seed).normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


def _landmarks(yaw: float) -> np.ndarray:
    return np.array([[100, 100], [200, 100], [150 + 100 * yaw, 130], [110, 160], [190, 160]], dtype=np.float32)


class TestLivenessSequence(unittest.TestCase):
    def _run(self, lc, frames, start=0.0, step=0.3, score=None):
        state = None
        for i, yaw in enumerate(frames):
            state = lc.update("E1", _landmarks(yaw), BBOX, 720, now=start + i * step, real_score=score)
        return state

    def test_two_random_steps_with_return_to_center(self):
        lc = LivenessChallenge(required_steps=2)
        with patch("core.liveness.random.choice", side_effect=[ChallengeType.TURN_LEFT, ChallengeType.TURN_RIGHT]):
            self.assertFalse(self._run(lc, [0.0, 0.25]).passed)
            # Chưa nhìn thẳng lại thì chưa ra bước 2
            self.assertTrue(lc.waiting_for_center)
            self.assertFalse(lc.update("E1", _landmarks(0.0), BBOX, 720, now=1.0).passed)
            self.assertTrue(lc.update("E1", _landmarks(-0.25), BBOX, 720, now=1.5).passed)

    def test_wrong_direction_fails_and_repeated_mistakes_lock(self):
        lc = LivenessChallenge(required_steps=1, max_wrong_turns=2, lock_seconds=15.0)
        with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_LEFT):
            first = self._run(lc, [0.0] * 4 + [-0.25] * 3, start=0.0)
            self.assertTrue(first.timed_out and first.wrong_turn)
            lc.reset()  # bước ra khỏi khung hình không xóa bộ đếm
            self.assertTrue(self._run(lc, [0.0] * 4 + [-0.25] * 3, start=5.0).timed_out)
            self.assertTrue(lc.update("E1", _landmarks(0.0), BBOX, 720, now=9.0).locked)
            self.assertFalse(lc.update("E1", _landmarks(0.0), BBOX, 720, now=25.0).locked)

    def test_looping_replay_video_is_mostly_rejected_by_challenge_alone(self):
        rng = random.Random(1)
        passed = 0
        trials = 400
        for _ in range(trials):
            lc = LivenessChallenge(required_steps=2)
            phase = rng.random() * 4
            for i in range(80):
                yaw = 0.25 * np.sin(2 * np.pi * (i / 10 + phase) / 4)
                st = lc.update("E1", _landmarks(yaw), BBOX, 720, now=i / 10)
                if st.passed:
                    passed += 1
                if st.passed or st.timed_out:
                    break
        self.assertLess(passed / trials, 0.40)

    def test_low_real_score_blocks_even_when_challenge_is_done(self):
        lc = LivenessChallenge(required_steps=1)
        with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_LEFT):
            self._run(lc, [0.0, 0.0, 0.0, 0.25], score=0.05)
            st = lc.update("E1", _landmarks(0.0), BBOX, 720, now=2.0, real_score=0.05)
        self.assertTrue(st.spoof_suspected)
        self.assertFalse(st.passed)

    def test_real_person_passes_and_later_swap_to_photo_revokes(self):
        lc = LivenessChallenge(required_steps=1)
        with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_LEFT):
            self.assertTrue(self._run(lc, [0.0, 0.0, 0.0, 0.25], score=0.95).passed)
            st = self._run(lc, [0.0] * 5, start=2.0, score=0.02)
        self.assertFalse(st.passed)
        self.assertTrue(st.spoof_suspected)


class TestAntiSpoofDetector(unittest.TestCase):
    def test_missing_model_is_unavailable_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            det = AntiSpoofDetector(model_dir=Path(tmp))
            self.assertFalse(det.initialize())
            self.assertIsNone(det.real_score(np.zeros((100, 100, 3), np.uint8), [10, 10, 50, 50]))

    def test_crop_stays_inside_image_at_borders(self):
        img = np.zeros((480, 640, 3), np.uint8)
        for bbox in ([0, 0, 200, 220], [500, 300, 640, 480], [250, 150, 350, 270], [0, 0, 640, 480]):
            for scale in (2.7, 4.0):
                self.assertEqual(crop_with_context(img, bbox, scale).shape, (80, 80, 3))


class TestAdminAuth(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.path = Path(self.tmp.name) / "config" / "admin_auth.json"
        self.now = 0.0
        self.auth = AdminAuthService(self.path, max_failures=3, lock_seconds=30, clock=lambda: self.now)

    def tearDown(self):
        self.tmp.cleanup()

    def test_setup_verify_and_no_plaintext(self):
        self.assertFalse(self.auth.is_configured)
        self.assertEqual(self.auth.set_initial_password("123").error_code, "WEAK_PASSWORD")
        self.assertTrue(self.auth.set_initial_password("mật-khẩu-1").ok)
        self.assertNotIn("mật-khẩu-1", self.path.read_text(encoding="utf-8"))
        self.assertTrue(self.auth.verify("mật-khẩu-1").ok)
        self.assertEqual(self.auth.set_initial_password("khác-123").error_code, "ALREADY_CONFIGURED")

    def test_lock_after_failures_and_corrupt_file_stays_closed(self):
        self.auth.set_initial_password("dung-mat-khau")
        codes = [self.auth.verify("sai").error_code for _ in range(3)]
        self.assertEqual(codes, ["WRONG_PASSWORD", "WRONG_PASSWORD", "LOCKED"])
        self.assertEqual(self.auth.verify("dung-mat-khau").error_code, "LOCKED")
        self.now = 31.0
        self.assertTrue(self.auth.verify("dung-mat-khau").ok)
        self.path.write_text("{hỏng", encoding="utf-8")
        self.assertTrue(self.auth.is_configured)
        self.assertEqual(self.auth.verify("dung-mat-khau").error_code, "AUTH_FILE_ERROR")

    def test_main_window_requires_password_to_leave_kiosk(self):
        from PySide6.QtWidgets import QDialog

        from ui.app import create_application

        self.auth.set_initial_password("dung-mat-khau")
        resources = MagicMock(spec=ResourceContainer)
        resources.is_initialized = False
        resources.camera_owner = None
        _app, window = create_application(argv=[], resources=resources, auth=self.auth)
        try:
            self.assertEqual(window.current_mode, "kiosk")
            with patch("ui.main_window.AdminAuthDialog.exec", return_value=QDialog.DialogCode.Rejected):
                window.kiosk_window.switch_to_admin.emit()
            self.assertEqual(window.current_mode, "kiosk")

            from ui.components.auth_dialog import AdminAuthDialog

            dlg = AdminAuthDialog(self.auth)
            dlg.edt_password.setText("sai")
            dlg.submit()
            self.assertNotEqual(dlg.result(), QDialog.DialogCode.Accepted)
            self.assertTrue(dlg.lbl_error.text())
            dlg.edt_password.setText("dung-mat-khau")
            dlg.submit()
            self.assertEqual(dlg.result(), QDialog.DialogCode.Accepted)

            with patch("ui.main_window.AdminAuthDialog.exec", return_value=QDialog.DialogCode.Accepted):
                window.kiosk_window.switch_to_admin.emit()
            self.assertEqual(window.current_mode, "admin")
        finally:
            window.close()


class TestAttendanceFixes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self.tmp.name) / "attendance.db"
        self.db = AttendanceDB(str(self.db_path))

    def tearDown(self):
        self.tmp.cleanup()

    def _record(self, when: str, mode: str, emp="E1", name="Đức Duy"):
        ts = datetime.strptime(when, "%Y-%m-%d %H:%M").replace(tzinfo=TZ_VN)
        with patch.object(attendance_db, "_now_utc", return_value=ts):
            return self.db.record(emp, name, mode)

    def test_vietnamese_search(self):
        self._record("2026-12-26 08:00", "check_in")
        self._record("2026-12-26 08:00", "check_in", "E2", "Nguyễn Văn ẢNH")
        for kw, expected in (("Đức", 1), ("đức", 1), ("ĐỨC", 1), ("duc", 1), ("ảnh", 1), ("nguyen", 1),
                             ("e1", 1), ("đúc", 0), ("%", 0), ("", 2)):
            self.assertEqual(self.db.count_records(search=kw), expected, kw)
            self.assertEqual(len(self.db.query_records(search=kw)), expected, kw)

    def test_forgotten_evening_checkout_does_not_block_next_morning(self):
        self._record("2026-12-24 17:30", "check_in")
        self.assertEqual(self._record("2026-12-25 08:00", "check_in")["action"], "check_in")
        old = self.db.query_records(end_date="2026-12-24")[0]
        self.assertEqual(old["work_seconds"], 0)
        self.assertIn("quên check-out", old["note"])

    def test_real_night_shift_still_works(self):
        self._record("2026-12-24 22:00", "check_in")
        res = self._record("2026-12-25 06:00", "check_out")
        self.assertEqual((res["action"], res["work_duration"]), ("check_out", "08:00:00"))

    def test_dashboard_counts_people_not_sessions(self):
        for when, mode in (("08:00", "check_in"), ("11:30", "check_out"), ("13:00", "check_in")):
            self._record(f"2026-12-26 {when}", mode)
        stats = self.db.get_dashboard_stats("2026-12-26")
        self.assertEqual((stats["checked_in"], stats["employees_present"]), (2, 1))

    def test_restore_ignores_stale_wal_after_crash(self):
        self._record("2026-12-26 08:00", "check_in", "OLD")
        backup = backup_sqlite(self.db_path, Path(self.tmp.name) / "bk")
        crashed = Path(self.tmp.name) / "crashed.db"
        hold = sqlite3.connect(self.db_path)
        try:
            hold.execute("SELECT COUNT(*) FROM attendance").fetchall()
            self._record("2026-12-26 09:00", "check_in", "NEW")
            for suffix in ("", "-wal", "-shm"):
                shutil.copy(str(self.db_path) + suffix, str(crashed) + suffix)
        finally:
            hold.close()
        restore_sqlite(backup, crashed, confirm=True)
        conn = sqlite3.connect(crashed)
        try:
            self.assertEqual(conn.execute("SELECT employee_id FROM attendance").fetchall(), [("OLD",)])
        finally:
            conn.close()


class TestEnrollmentQuality(unittest.TestCase):
    def test_sharpness_rejects_blur_not_darkness(self):
        # Mảng sáng/tối lớn (cấu trúc khuôn mặt) + chi tiết nhỏ (da, tóc)
        img = np.full((112, 112, 3), 60, np.uint8)
        cv2.circle(img, (56, 56), 40, (190, 190, 190), -1)
        noise = np.random.default_rng(0).integers(0, 40, img.shape, dtype=np.uint8)
        img = cv2.add(img, noise)
        sharp, dark = face_sharpness(img), face_sharpness((img * 0.4).astype(np.uint8))
        self.assertGreater(sharp, config.ENROLL_MIN_SHARPNESS)
        self.assertAlmostEqual(dark / sharp, 1.0, delta=0.15)
        self.assertLess(face_sharpness(cv2.GaussianBlur(img, (0, 0), 6)), config.ENROLL_MIN_SHARPNESS)
        self.assertIsNone(face_sharpness(np.zeros((112, 112, 3), np.uint8)))

    def test_identity_groups(self):
        a, b = _unit(1), _unit(2)
        self.assertEqual(count_identity_groups([a, _near(a, 3), _near(a, 4)], 0.3), 1)
        self.assertEqual(count_identity_groups([a, _near(a, 3), b, _near(b, 4)], 0.3), 2)

    def test_registration_rejects_photos_of_two_people(self):
        p = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)
        p._initialized, p.MIN_FACE_SCORE, p.MIN_FACE_SIZE = True, 0.5, 60
        p.detector, p.recognizer, p.store = MagicMock(), MagicMock(), MagicMock()
        p.store.employee_exists.return_value = False
        p.detector.detect.return_value = [DetectedFace(BBOX.astype(int), np.zeros((5, 2)), 0.9)]
        p.recognizer.extract_embedding.side_effect = [SimpleNamespace(embedding=_unit(i)) for i in (1, 2)]
        ok, msg = p.register_employee("E1", "Nguyen Van A", [np.zeros((9, 9, 3), np.uint8)] * 2)
        self.assertFalse(ok)
        self.assertIn("nhiều người", msg)
        p.store.add_multiple_embeddings.assert_not_called()


class TestStoreAndServices(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.patches = [
            patch.object(config, "QDRANT_MODE", "memory"),
            patch.object(config, "DATA_DIR", self.tmp.name),
            patch.object(config, "SIMILARITY_THRESHOLD", 0.5),
            patch.object(config, "AMBIGUITY_GAP", 0.05),
        ]
        for p in self.patches:
            p.start()

        def _factory():
            p = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)
            p._initialized, p.MIN_FACE_SCORE, p.MIN_FACE_SIZE = True, 0.5, 60
            p.detector, p.recognizer, p.store = MagicMock(), MagicMock(), VectorStore()
            p.store.initialize()
            return p

        self.res = ResourceContainer(
            pipeline_factory=_factory,
            db_factory=lambda: AttendanceDB(str(Path(self.tmp.name) / "a.db")),
        )
        self.res.initialize()
        self.svc = EmployeeService(self.res)
        self.store = self.res.pipeline.store

    def tearDown(self):
        self.res.shutdown()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def _register(self, emp_id, embeddings, **kw):
        res = self.svc.register_employee(emp_id, f"Ten {emp_id}", [], embeddings=embeddings, **kw)
        self.assertTrue(res.ok, res.message)

    def test_snapshot_reused_between_faces_but_refreshed_after_writes(self):
        self._register("E1", [_unit(1)])
        self.assertEqual(self.store.match_with_status(_unit(1))[1], "recognized")
        with patch.object(self.store, "_build_recognition_snapshot", side_effect=AssertionError("phải dùng cache")):
            self.assertEqual(self.store.match_with_status(_unit(1))[1], "recognized")
        self._register("E2", [_unit(2)])
        self.assertEqual(self.store.match_with_status(_unit(2))[0].employee_id, "E2")
        self.svc.delete_employee("E1", data_dir=self.tmp.name)
        self.assertEqual(self.store.match_with_status(_unit(1)), (None, "unknown"))

    def test_stale_cache_from_other_process_is_corrected_on_retry(self):
        self._register("E1", [_unit(1)])
        self.store.match_with_status(_unit(1))
        stale = self.store._snapshot_cache
        self._register("E1", [_near(_unit(1), 9)], replace_existing=True)
        self.store._snapshot_cache = (stale[0] + 100, stale[1])  # như thể tiến trình khác vừa ghi
        best, status = self.store.match_with_status(_unit(1))
        self.assertIn(status, ("recognized", "unknown"))
        if best is not None:
            self.assertEqual(best.payload["generation_id"], self.store.get_employee_meta("E1")["active_generation"])

    def test_ambiguity_found_when_one_person_fills_the_top_results(self):
        base = _unit(1)
        self._register("E1", [_near(base, s, 0.002) for s in range(10, 18)])
        # Ghi thẳng để mô phỏng dữ liệu cũ đăng ký trùng trước khi có bước kiểm tra
        self.store.add_embedding("E2", "Ten E2", _near(base, 50, 0.004))
        self.assertEqual(self.store.match_with_status(base)[1], "ambiguous")

    def test_one_person_with_many_samples_still_recognized(self):
        base = _unit(1)
        self._register("E1", [_near(base, s, 0.002) for s in range(60)])
        best, status = self.store.match_with_status(base)
        self.assertEqual((best.employee_id, status), ("E1", "recognized"))

    def test_find_duplicate_faces_in_existing_data(self):
        self._register("E1", [_unit(1)])
        self._register("E3", [_unit(3)])
        self.assertEqual(self.svc.find_duplicate_faces().data, [])
        self.store.add_embedding("E2", "Ten E2", _near(_unit(1), 5))
        pairs = self.svc.find_duplicate_faces().data
        self.assertEqual([(p["employee_id_1"], p["employee_id_2"]) for p in pairs], [("E1", "E2")])

    def test_model_failure_is_reported_instead_of_no_face(self):
        det = FaceDetector()
        det._initialized, det._app = True, MagicMock()
        det._app.get.side_effect = RuntimeError("GPU device removed")
        img = np.zeros((100, 100, 3), np.uint8)
        self.assertEqual(det.detect(img), [])
        with self.assertRaises(FaceDetectionError):
            det.detect(img, raise_on_error=True)
        self.res.pipeline.detector = det
        self.assertEqual(RecognitionService(self.res).recognize_frame(img).error_code, "RECOGNITION_ERROR")
        self.assertFalse(self.svc.register_employee("E9", "Ten E9", [img]).ok)

    def test_admin_stays_responsive_while_ai_is_running(self):
        entered, release = threading.Event(), threading.Event()

        def _slow_detect(*_a, **_k):
            entered.set()
            release.wait(5)
            return []

        self.res.pipeline.detector.detect.side_effect = _slow_detect
        t = threading.Thread(target=lambda: self.svc.register_employee("E1", "Ten E1", [np.zeros((9, 9, 3))]))
        t.start()
        try:
            self.assertTrue(entered.wait(5))
            done = threading.Event()
            threading.Thread(target=lambda: (self.svc.list_employees(), done.set()), daemon=True).start()
            self.assertTrue(done.wait(2), "Danh sách nhân viên bị chặn bởi luồng AI")
        finally:
            release.set()
            t.join(5)

    def test_camera_uses_configured_resolution(self):
        cap = MagicMock()
        cap.isOpened.return_value = True
        with patch("cv2.VideoCapture", return_value=cap):
            self.res.acquire_camera("kiosk", source=0)
        cap.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        self.res.release_camera("kiosk")


class TestSettingsBackupCancel(unittest.TestCase):
    def test_cancel_does_not_create_backup(self):
        from PySide6.QtWidgets import QApplication

        from application.controllers.admin_controller import AdminController
        from ui.admin.pages.settings_page import SettingsPage

        _app = QApplication.instance() or QApplication([])
        resources = MagicMock(spec=ResourceContainer)
        resources.is_initialized = True
        controller = AdminController(resources)
        page = SettingsPage(controller)
        with patch("ui.admin.pages.settings_page.QFileDialog.getExistingDirectory", return_value=""), \
             patch.object(controller, "backup_database") as backup:
            page._backup_now()
        backup.assert_not_called()


if __name__ == "__main__":
    unittest.main()
