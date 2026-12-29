"""Phase 3 end-to-end controller, auto-cancellation, fault handling, and headless PySide6 Kiosk UI tests.

Uses isolated temporary SQLite databases, Qdrant `:memory:`, virtual cameras, and `QT_QPA_PLATFORM=offscreen`.
"""

import ast
import os
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from qdrant_client import QdrantClient

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from PySide6.QtWidgets import QApplication

from application.controllers.kiosk_controller import KioskController
from application.resources.resource_container import ResourceContainer
from application.services.models import ServiceResult
from application.workers.kiosk_models import (
    AttendanceAction,
    AttendanceFeedbackStatus,
    CameraFramePayload,
    CameraState,
    CancelReason,
    KioskSessionState,
    LivenessPhase,
    WorkerErrorCode,
    WorkerErrorEvent,
)
from core.attendance_db import TZ_VN, AttendanceDB
from core.config import config
from core.face_detector import DetectedFace
from core.liveness import ChallengeType
from core.pipeline import FaceRecognitionPipeline, FrameResult, RecognitionResult, RecognitionStatus
from core.vector_store import SearchResult, VectorStore
from ui.kiosk.kiosk_window import KioskWindow


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _make_memory_pipeline() -> FaceRecognitionPipeline:
    store = VectorStore()
    store._client = QdrantClient(":memory:")
    store._ensure_collection()
    store._initialized = True

    pipeline = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)
    pipeline._initialized = True
    pipeline.MIN_FACE_SCORE = 0.5
    pipeline.MIN_FACE_SIZE = 60
    pipeline.detector = MagicMock()
    pipeline.detector._initialized = True
    pipeline.recognizer = MagicMock()
    pipeline.recognizer._initialized = True
    pipeline.store = store
    return pipeline


def _make_face(
    bbox=(420, 300, 580, 500),
    emp_id="EMP01",
    full_name="Nguyễn Văn Anh",
    similarity=0.91,
    status=RecognitionStatus.RECOGNIZED,
    nose_x=500.0,
    left_eye_x=455.0,
    right_eye_x=545.0,
) -> RecognitionResult:
    landmarks = np.array(
        [
            [left_eye_x, 360.0],
            [right_eye_x, 360.0],
            [nose_x, 400.0],
            [left_eye_x + 5.0, 445.0],
            [right_eye_x - 5.0, 445.0],
        ],
        dtype=np.float32,
    )
    df = DetectedFace(
        bbox=np.array(bbox, dtype=np.float32),
        landmarks=landmarks,
        score=0.96,
    )
    match = (
        SearchResult(
            employee_id=emp_id,
            full_name=full_name,
            similarity=similarity,
            point_id="p1",
            payload={},
        )
        if status == RecognitionStatus.RECOGNIZED
        else None
    )
    return RecognitionResult(
        status=status,
        detected_face=df,
        embedding=_unit_vec(42) if status == RecognitionStatus.RECOGNIZED else None,
        match=match,
        processing_time_ms=10.0,
    )


class TestPhase3KioskControllerAndUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp_dir.name)
        self.db_path = self.root / "kiosk_phase3.db"
        self.patches = [
            patch.object(config, "QDRANT_COLLECTION", "test_phase3_kiosk"),
            patch.object(config, "DATA_DIR", str(self.root)),
        ]
        for p in self.patches:
            p.start()

        self.resources = ResourceContainer(
            db_path=str(self.db_path),
            pipeline_factory=_make_memory_pipeline,
            db_factory=lambda: AttendanceDB(str(self.db_path)),
        )
        self.resources.initialize()
        self.controller = KioskController(
            self.resources,
            require_liveness=True, liveness_steps=1,
            max_stale_sec=1.5,
            min_iou=0.25,
            liveness_timeout_sec=8.0,
        )

    def tearDown(self):
        self.controller.shutdown(timeout=1.5)
        self.resources.shutdown()
        for p in reversed(self.patches):
            p.stop()
        self.tmp_dir.cleanup()

    def _feed_faces(self, faces, ts: float, seq: int, now: float = None, service_result=None):
        sr = service_result
        if sr is None:
            sr = ServiceResult.success(FrameResult(results=faces, frame_time_ms=16.0, face_count=len(faces)))
        pkt = self.controller.recognition_worker.evaluate_service_result(
            service_result=sr,
            frame_w=1000,
            frame_h=1000,
            captured_at=ts,
            sequence_number=seq,
            now=ts,
        )
        accepted = self.controller.handle_recognition_packet(pkt, now=now if now is not None else ts)
        return pkt, accepted

    @patch.multiple("core.liveness.LivenessChallenge", OBSERVE_SEC=(0.0, 0.0), MIN_REACTION_SEC=0.0)
    def test_e2e_happy_path_multiface_priority_liveness_checkin_checkout(self):
        t_in = datetime(2026, 12, 20, 8, 30, 0, tzinfo=TZ_VN)
        t_out = t_in + timedelta(hours=8)

        outside_huge = _make_face(bbox=(10, 10, 260, 260), emp_id="EMP99", full_name="Người Ngoài Vùng")
        inside_small = _make_face(bbox=(440, 420, 540, 520), emp_id="EMP02", full_name="Trần Thị B")
        inside_large = _make_face(bbox=(420, 300, 580, 500), emp_id="EMP01", full_name="Nguyễn Văn Anh", nose_x=500.0)
        err_face = _make_face(bbox=(750, 100, 850, 200), status=RecognitionStatus.ERROR)

        with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_LEFT):
            # Step 1: Multi-face recognition -> Priority Zone picks largest eligible (EMP01)
            self._feed_faces([outside_huge, inside_small, inside_large, err_face], ts=100.0, seq=1)
            state = self.controller.get_ui_state()
            self.assertEqual(state.session_state, KioskSessionState.TRACKING)
            self.assertEqual(state.selected_employee_id, "EMP01")
            self.assertEqual(state.liveness.phase, LivenessPhase.CHALLENGE_ACTIVE)
            self.assertFalse(state.can_check_in)
            self.assertFalse(state.can_check_out)

            # Intent must be blocked before liveness passes
            self.assertFalse(self.controller.request_attendance_intent(AttendanceAction.CHECK_IN, now=100.1))
            self.assertEqual(self.resources.db.get_today(), [])

            # Step 2: Head-turn LEFT on unflipped image (nose_x shifts right -> yaw > 0.14) -> Liveness PASS
            turned_emp1 = _make_face(bbox=(420, 300, 580, 500), emp_id="EMP01", full_name="Nguyễn Văn Anh", nose_x=522.0)
            self._feed_faces([outside_huge, inside_small, turned_emp1], ts=100.5, seq=2)
            state = self.controller.get_ui_state()
            self.assertEqual(state.liveness.phase, LivenessPhase.PASSED)
            self.assertTrue(state.can_check_in)
            self.assertTrue(state.can_check_out)

            # Still NO automatic attendance written before explicit intent + confirmation
            self.assertEqual(self.resources.db.get_today(), [])

            # Step 3: Explicit CHECK_IN intent -> PENDING_CONFIRM
            self.assertTrue(self.controller.request_attendance_intent(AttendanceAction.CHECK_IN, now=100.6))
            state = self.controller.get_ui_state()
            self.assertEqual(state.session_state, KioskSessionState.PENDING_CONFIRM)
            self.assertIsNotNone(state.pending_confirmation)
            self.assertEqual(state.pending_confirmation.employee_id, "EMP01")
            self.assertEqual(state.pending_confirmation.action, AttendanceAction.CHECK_IN)

            # Step 4: Explicit Final Confirmation -> commits via AttendanceService
            with patch("core.attendance_db._now_utc", return_value=t_in.astimezone()):
                res_in = self.controller.confirm_attendance(now=100.8)
            self.assertTrue(res_in.ok, res_in.message)
            self.assertEqual(res_in.data["action"], "check_in")
            self.assertEqual(self.controller.get_ui_state().feedback.status, AttendanceFeedbackStatus.SUCCESS)

            # Duplicate confirm immediately rejected
            dup = self.controller.confirm_attendance(now=100.9)
            self.assertFalse(dup.ok)
            self.assertEqual(dup.error_code, "INVALID_STATE")

            # Liveness was reset after successful check-in -> must pass fresh liveness for CHECK_OUT
            self.assertFalse(self.controller.request_attendance_intent(AttendanceAction.CHECK_OUT, now=101.0))

            self._feed_faces([inside_large], ts=101.2, seq=3)
            self._feed_faces([turned_emp1], ts=101.5, seq=4)
            self.assertTrue(self.controller.request_attendance_intent(AttendanceAction.CHECK_OUT, now=101.6))

            with patch("core.attendance_db._now_utc", return_value=t_out.astimezone()):
                res_out = self.controller.confirm_attendance(now=101.8)
            self.assertTrue(res_out.ok, res_out.message)
            self.assertEqual(res_out.data["action"], "check_out")

        rows = self.resources.db.query_records(start_date="2026-12-20", end_date="2026-12-20")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["employee_id"], "EMP01")
        self.assertEqual(rows[0]["check_in_vn"], "08:30:00")
        self.assertEqual(rows[0]["check_out_vn"], "16:30:00")

    def test_auto_cancel_on_face_lost_identity_change_bbox_jump_and_stale(self):
        ctrl = KioskController(self.resources, require_liveness=False, max_stale_sec=1.5, min_iou=0.25)
        self.addCleanup(ctrl.shutdown)

        cancelled_reasons = []
        ctrl.signals.confirmation_cancelled.connect(cancelled_reasons.append)

        def feed(faces, ts, seq, now=None):
            sr = ServiceResult.success(FrameResult(results=faces, frame_time_ms=10.0, face_count=len(faces)))
            pkt = ctrl.recognition_worker.evaluate_service_result(sr, 1000, 1000, ts, seq, now=ts)
            return ctrl.handle_recognition_packet(pkt, now=now if now is not None else ts)

        emp1 = _make_face(bbox=(420, 300, 580, 500), emp_id="EMP01", full_name="User A")
        emp2 = _make_face(bbox=(420, 300, 580, 500), emp_id="EMP02", full_name="User B")

        # 1. Face disappears during PENDING_CONFIRM -> auto-cancel immediately with FACE_LOST
        feed([emp1], ts=10.0, seq=1)
        self.assertTrue(ctrl.request_attendance_intent(AttendanceAction.CHECK_IN, now=10.1))
        feed([], ts=10.2, seq=2)
        self.assertEqual(ctrl.get_ui_state().session_state, KioskSessionState.IDLE)
        self.assertIsNone(ctrl.get_ui_state().pending_confirmation)
        self.assertEqual(cancelled_reasons[-1], CancelReason.FACE_LOST)

        # 2. Identity changes during PENDING_CONFIRM -> auto-cancel immediately with IDENTITY_CHANGED
        feed([emp1], ts=20.0, seq=3)
        self.assertTrue(ctrl.request_attendance_intent(AttendanceAction.CHECK_IN, now=20.1))
        feed([emp2], ts=20.2, seq=4)
        self.assertEqual(ctrl.get_ui_state().session_state, KioskSessionState.TRACKING)
        self.assertIsNone(ctrl.get_ui_state().pending_confirmation)
        self.assertEqual(cancelled_reasons[-1], CancelReason.IDENTITY_CHANGED)

        # 3. Bbox discontinuity (same ID, IoU=0 inside zone) -> auto-cancel with BBOX_DISCONTINUITY
        emp1_left = _make_face(bbox=(310, 250, 410, 370), emp_id="EMP01", full_name="User A")
        emp1_right = _make_face(bbox=(580, 620, 680, 740), emp_id="EMP01", full_name="User A")
        feed([emp1_left], ts=30.0, seq=5)
        self.assertTrue(ctrl.request_attendance_intent(AttendanceAction.CHECK_IN, now=30.1))
        feed([emp1_right], ts=30.2, seq=6)
        self.assertEqual(ctrl.get_ui_state().session_state, KioskSessionState.TRACKING)
        self.assertEqual(cancelled_reasons[-1], CancelReason.BBOX_DISCONTINUITY)

        # 4. Out-of-order sequence rejected & stale timestamp auto-cancels PENDING_CONFIRM
        feed([emp1], ts=40.0, seq=7)
        self.assertFalse(feed([emp1], ts=40.1, seq=6))  # older sequence rejected
        self.assertTrue(ctrl.request_attendance_intent(AttendanceAction.CHECK_IN, now=40.1))
        self.assertFalse(feed([emp1], ts=40.2, seq=8, now=45.0))  # stale timestamp > 1.5s
        self.assertIsNone(ctrl.get_ui_state().pending_confirmation)
        self.assertEqual(cancelled_reasons[-1], CancelReason.STALE_RESULT)

        # Confirming after stale result writes nothing to DB
        self.assertEqual(self.resources.db.get_today(), [])

    def test_fault_camera_and_qdrant_errors_in_controller_and_headless_ui(self):
        window = KioskWindow(self.controller, auto_start_on_show=False)
        self.addCleanup(window.close)

        # Put controller into PENDING_CONFIRM first (without liveness using no-liveness controller)
        ctrl = KioskController(self.resources, require_liveness=False)
        win = KioskWindow(ctrl, auto_start_on_show=False)
        self.addCleanup(win.close)

        emp1 = _make_face(bbox=(420, 300, 580, 500), emp_id="EMP01", full_name="Nguyễn Văn Anh")
        sr = ServiceResult.success(FrameResult(results=[emp1], frame_time_ms=12.0, face_count=1))
        pkt = ctrl.recognition_worker.evaluate_service_result(sr, 1000, 1000, 50.0, 1, now=50.0)
        ctrl.handle_recognition_packet(pkt, now=50.0)
        self.assertTrue(ctrl.request_attendance_intent(AttendanceAction.CHECK_IN, now=50.1))
        self._app.processEvents()
        self.assertFalse(win.confirmation_panel.isHidden())

        # Fault 1: Qdrant disconnected -> cancels confirmation, disables intent, shows warning banner without crashing
        qdrant_sr = ServiceResult.failure("QDRANT_UNAVAILABLE", "Connection refused")
        pkt_err = ctrl.recognition_worker.evaluate_service_result(qdrant_sr, 1000, 1000, 50.3, 2, now=50.3)
        ctrl.handle_recognition_packet(pkt_err, now=50.3)
        self._app.processEvents()

        self.assertTrue(win.confirmation_panel.isHidden())
        self.assertFalse(win.check_in_btn.isEnabled())
        self.assertFalse(win.check_out_btn.isEnabled())
        self.assertFalse(win.warning_banner.isHidden())
        self.assertIn("Qdrant", win.warning_label.text())

        # Fault 2: Camera disconnected -> shows warning banner + Reconnect button without crashing
        cam_err = WorkerErrorEvent(
            code=WorkerErrorCode.CAMERA_DISCONNECTED,
            detail="Read timeout",
            recoverable=True,
            timestamp=50.5,
        )
        ctrl._on_worker_error(cam_err)
        self._app.processEvents()
        self.assertFalse(win.warning_banner.isHidden())
        self.assertFalse(win.reconnect_btn.isHidden())

        # Recovery when Qdrant + camera return
        ctrl._on_camera_state_change(CameraState.RUNNING)
        pkt_ok = ctrl.recognition_worker.evaluate_service_result(sr, 1000, 1000, 50.7, 3, now=50.7)
        ctrl.handle_recognition_packet(pkt_ok, now=50.7)
        self._app.processEvents()
        self.assertTrue(win.warning_banner.isHidden())
        self.assertTrue(win.check_in_btn.isEnabled())

    @patch.multiple("core.liveness.LivenessChallenge", OBSERVE_SEC=(0.0, 0.0), MIN_REACTION_SEC=0.0)
    def test_kiosk_ui_smoke_offscreen_rendering_confirmation_and_close_teardown(self):
        ctrl = KioskController(self.resources, require_liveness=True, liveness_steps=1)
        win = KioskWindow(ctrl, auto_start_on_show=False)
        win.resize(1100, 680)

        # Feed synthetic RGB frame + Vietnamese recognized face and render offscreen pixmap
        rgb = np.full((480, 640, 3), 30, dtype=np.uint8)
        frame_payload = CameraFramePayload(
            frame_rgb=rgb,
            frame_w=640,
            frame_h=480,
            timestamp=200.0,
            sequence_number=1,
        )
        ctrl._on_camera_state_change(CameraState.RUNNING)
        ctrl.signals.frame_ready.emit(frame_payload)

        with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_RIGHT):
            f_straight = _make_face(
                bbox=(240, 160, 400, 340),
                emp_id="EMP07",
                full_name="Phạm Thị Ánh Tuyết",
                nose_x=320.0,
                left_eye_x=280.0,
                right_eye_x=360.0,
            )
            sr1 = ServiceResult.success(FrameResult(results=[f_straight], frame_time_ms=15.0, face_count=1))
            pkt1 = ctrl.recognition_worker.evaluate_service_result(sr1, 640, 480, 200.0, 1, now=200.0)
            ctrl.handle_recognition_packet(pkt1, now=200.0)
            self._app.processEvents()

            self.assertIn("Phạm Thị Ánh Tuyết", win.employee_label.text())
            self.assertIn("EMP07", win.employee_label.text())
            self.assertFalse(win.check_in_btn.isEnabled())

            # Turn right on unflipped image -> nose shifts left -> yaw < -0.14 -> PASS
            f_turned = _make_face(
                bbox=(240, 160, 400, 340),
                emp_id="EMP07",
                full_name="Phạm Thị Ánh Tuyết",
                nose_x=296.0,
                left_eye_x=280.0,
                right_eye_x=360.0,
            )
            sr2 = ServiceResult.success(FrameResult(results=[f_turned], frame_time_ms=15.0, face_count=1))
            pkt2 = ctrl.recognition_worker.evaluate_service_result(sr2, 640, 480, 200.3, 2, now=200.3)
            ctrl.handle_recognition_packet(pkt2, now=200.3)
            self._app.processEvents()

            self.assertTrue(win.check_in_btn.isEnabled())
            self.assertTrue(win.check_out_btn.isEnabled())

            # Exercise QPainter paintEvent offscreen (Priority Zone + bounding boxes + Vietnamese label)
            pixmap = win.camera_view.grab()
            self.assertFalse(pixmap.isNull())
            self.assertGreater(pixmap.width(), 0)

            # Trigger CHECK_IN intent -> Final Confirmation panel appears with full employee details
            self.assertTrue(ctrl.request_attendance_intent(AttendanceAction.CHECK_IN, now=200.4))
            self._app.processEvents()
            self.assertFalse(win.confirmation_panel.isHidden())
            self.assertIn("Phạm Thị Ánh Tuyết", win.confirm_employee_label.text())
            self.assertIn("EMP07", win.confirm_employee_label.text())
            self.assertIn("vào", win.confirm_action_label.text())

            # Confirm attendance via controller
            res = ctrl.confirm_attendance(now=200.5)
            self._app.processEvents()
            self.assertTrue(res.ok, res.message)
            self.assertTrue(win.confirmation_panel.isHidden())
            self.assertIn("Đã vào lúc", win.headline_label.text())

        # Window close teardown stops timers & workers cleanly
        win.close()
        self._app.processEvents()
        self.assertFalse(win._clock_timer.isActive())
        self.assertFalse(win._feedback_timer.isActive())
        self.assertFalse(ctrl.is_running)

    def test_live_threaded_workers_pipeline_async_confirm_and_safe_shutdown(self):
        # End-to-end threaded flow: CameraWorker -> RecognitionWorker -> KioskController -> Signals -> KioskWindow
        ctrl = KioskController(self.resources, require_liveness=False)
        win = KioskWindow(ctrl, auto_start_on_show=False)
        self.addCleanup(win.close)

        frame_bgr = np.full((480, 640, 3), 64, dtype=np.uint8)
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.read.return_value = (True, frame_bgr)

        emp_face = _make_face(
            bbox=(240, 160, 400, 340),
            emp_id="EMP09",
            full_name="Lê Minh Tuấn",
        )
        fake_fr = FrameResult(results=[emp_face], frame_time_ms=10.0, face_count=1)

        with patch("cv2.VideoCapture", return_value=fake_cap), \
             patch.object(self.resources.pipeline, "process_frame", return_value=fake_fr):
            ctrl.start_kiosk(source=0)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                self._app.processEvents()
                if ctrl.get_ui_state().can_check_in:
                    break
                time.sleep(0.02)

            self.assertTrue(ctrl.get_ui_state().can_check_in)
            self.assertEqual(ctrl.get_ui_state().selected_employee_id, "EMP09")

            # Request CHECK_IN & confirm asynchronously from UI thread without blocking
            self.assertTrue(ctrl.request_attendance_intent(AttendanceAction.CHECK_IN))
            self._app.processEvents()
            self.assertFalse(win.confirmation_panel.isHidden())

            self.assertTrue(ctrl.confirm_attendance_async())
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                self._app.processEvents()
                if ctrl.get_ui_state().feedback.status == AttendanceFeedbackStatus.SUCCESS:
                    break
                time.sleep(0.02)

            self.assertEqual(ctrl.get_ui_state().feedback.status, AttendanceFeedbackStatus.SUCCESS)
            self.assertEqual(len(self.resources.db.get_today()), 1)
            self.assertEqual(self.resources.db.get_today()[0]["employee_id"], "EMP09")

            # Safe teardown within short timeout releases camera & joins worker threads
            t0 = time.monotonic()
            win.close()
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 2.0)
            self.assertFalse(ctrl.camera_worker.is_running)
            self.assertFalse(ctrl.recognition_worker.is_running)
            self.assertIsNone(self.resources.camera_owner)

    def test_ui_kiosk_import_hygiene_no_infrastructure_imports(self):
        kiosk_dir = BASE_DIR / "ui" / "kiosk"
        forbidden_roots = {"sqlite3", "qdrant_client", "cv2", "core"}
        py_files = list(kiosk_dir.glob("*.py"))
        self.assertGreater(len(py_files), 0)

        for py_file in py_files:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        self.assertNotIn(
                            root,
                            forbidden_roots,
                            f"Forbidden import '{alias.name}' found in {py_file.name}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    self.assertNotIn(
                        root,
                        forbidden_roots,
                        f"Forbidden import 'from {node.module}' found in {py_file.name}",
                    )


if __name__ == "__main__":
    unittest.main()
