"""Tự chấm công vào/ra, vòng quét khuôn mặt và trang Tổng quan."""

import os
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PySide6.QtWidgets import QApplication

import core.attendance_db as attendance_db
from application.controllers.kiosk_controller import KioskController
from application.services.models import ServiceResult
from application.workers.kiosk_models import (
    AttendanceAction,
    AttendanceFeedbackStatus,
    CameraState,
    LivenessChallengeKind,
    LivenessPhase,
    LivenessSnapshot,
)
from core.attendance_db import AttendanceDB
from core.face_detector import DetectedFace
from core.liveness import ChallengeType
from core.pipeline import FrameResult, RecognitionResult, RecognitionStatus
from ui.admin.pages.dashboard_page import build_day_rows
from ui.components.day_timeline import axis_range
from ui.kiosk.camera_view import LEFT, CameraViewportWidget
from ui.kiosk.kiosk_window import KioskWindow
from ui.kiosk.presentation import describe_state, format_work_duration

CHOICE = "core.liveness.random.choice"


def _face(emp="E1", yaw=0.0, status=RecognitionStatus.RECOGNIZED):
    lm = np.array([[600, 340], [680, 340], [640 + 80 * yaw, 390], [610, 440], [670, 440]], np.float32)
    return RecognitionResult(
        status=status,
        detected_face=DetectedFace(bbox=np.array([540, 250, 740, 490]), landmarks=lm, score=0.9,
                                   face_image=np.zeros((4, 4, 3), np.uint8)),
        embedding=None,
        match=SimpleNamespace(employee_id=emp, full_name=f"Tên {emp}", similarity=0.9, payload={}) if emp else None,
        processing_time_ms=1.0,
        real_score=0.95,
    )


class AutoAttendanceCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = AttendanceDB(os.path.join(self.tmp.name, "a.db"), sync_enabled=False)
        self.res = MagicMock()
        self.res.db = self.db
        self.res.sync = None
        self.res.is_initialized = True
        self.ctrl = self._controller(require_liveness=False)
        self.clock = 1000.0
        self.seq = 0
        # Giờ giữa trưa để cộng thêm vài phút không bao giờ sang ngày khác
        self.wall = datetime.now(attendance_db.TZ_VN).replace(hour=12, minute=0, second=0, microsecond=0)
        patcher = patch.object(attendance_db, "_now_utc", side_effect=lambda: self.wall.astimezone(attendance_db.timezone.utc))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _controller(self, **kw):
        ctrl = KioskController(self.res, auto_attendance=True, liveness_steps=1, **kw)
        ctrl._on_camera_state_change(CameraState.RUNNING)
        return ctrl

    def feed(self, *faces, dt=0.35):
        self.clock += dt
        self.seq += 1
        res = ServiceResult.success(FrameResult(results=list(faces), frame_time_ms=1.0, face_count=len(faces)))
        pkt = self.ctrl.recognition_worker.evaluate_service_result(res, 1280, 720, self.clock, self.seq, now=self.clock)
        with patch("application.controllers.kiosk_controller.time.time", return_value=self.clock):
            self.ctrl.handle_recognition_packet(pkt, now=self.clock)
            thread = self.ctrl._submit_thread
            if thread is not None:
                thread.join(5)
        return self.ctrl.get_ui_state()

    def leave(self):
        for _ in range(12):
            self.feed()

    def rows(self):
        return self.db.get_today()


class TestAutoInOut(AutoAttendanceCase):
    def test_in_then_out_without_any_button(self):
        self.feed(_face())
        self.assertEqual(len(self.rows()), 1)
        self.assertIsNone(self.rows()[0]["check_out_vn"])
        self.leave()
        self.wall += timedelta(minutes=30)
        state = self.feed(_face())
        self.assertEqual(state.feedback.action, AttendanceAction.CHECK_OUT)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.rows()[0]["work_seconds"], 1800)

    def test_standing_still_never_turns_into_check_out(self):
        """Đứng trước camera rất lâu, kể cả quá thời gian chờ, vẫn chỉ là một lượt vào."""
        for _ in range(60):
            self.wall += timedelta(minutes=1)
            state = self.feed(_face())
        self.assertIsNone(self.rows()[0]["check_out_vn"])
        self.assertTrue(state.already_recorded)

    def test_brief_detection_loss_does_not_rearm(self):
        self.feed(_face())
        self.wall += timedelta(minutes=30)
        for _ in range(4):
            self.feed()
            self.feed(_face())
        self.assertIsNone(self.rows()[0]["check_out_vn"])

    def test_coming_back_too_soon_is_explained_not_recorded(self):
        self.feed(_face())
        self.leave()
        self.wall += timedelta(seconds=60)
        state = self.feed(_face())
        self.assertEqual(state.feedback.status, AttendanceFeedbackStatus.REJECTED)
        self.assertIn("chờ", state.feedback.message)
        self.assertIsNone(self.rows()[0]["check_out_vn"])

    def test_next_person_is_recorded_right_after(self):
        self.feed(_face("E1"))
        for _ in range(4):
            self.feed(_face("E2"))
        self.assertEqual({r["employee_id"] for r in self.rows()}, {"E1", "E2"})

    def test_unknown_face_is_never_recorded(self):
        for _ in range(10):
            self.feed(_face(None, status=RecognitionStatus.UNKNOWN))
        self.assertEqual(self.rows(), [])

    def test_database_error_is_shown_and_retried(self):
        with patch.object(self.db, "next_action", side_effect=RuntimeError("hỏng")):
            self.assertEqual(self.feed(_face()).feedback.status, AttendanceFeedbackStatus.ERROR)
        self.feed(_face())
        self.assertEqual(len(self.rows()), 1)


class TestAutoNeedsLiveness(AutoAttendanceCase):
    def setUp(self):
        super().setUp()
        self.ctrl = self._controller(require_liveness=True)

    def test_records_only_after_head_turn_and_then_stops_asking(self):
        with patch(CHOICE, return_value=ChallengeType.TURN_LEFT):
            for _ in range(5):
                state = self.feed(_face())
            self.assertEqual(self.rows(), [])
            self.assertEqual(state.liveness.phase, LivenessPhase.CHALLENGE_ACTIVE)
            half = self.feed(_face(yaw=0.07))
            self.assertAlmostEqual(half.liveness.turn_progress, 0.5, delta=0.1)
            self.feed(_face(yaw=0.3))
            for _ in range(3):
                state = self.feed(_face())
        self.assertEqual(len(self.rows()), 1)
        self.assertTrue(state.already_recorded)
        self.assertEqual(state.liveness.phase, LivenessPhase.INACTIVE)


class TestKioskScreen(AutoAttendanceCase):
    def test_shows_result_and_hides_manual_controls(self):
        win = KioskWindow(self.ctrl, auto_start_on_show=False)
        self.addCleanup(win.close)
        self.feed(_face())
        self.app.processEvents()
        self.assertIn("Đã vào lúc 12:00", win.headline_label.text())
        self.assertIn("Tên E1", win.employee_label.text())
        self.assertTrue(win.manual_panel.isHidden())
        self.assertEqual(win.camera_view.lit_fraction, 1.0)

    def test_ring_fills_on_the_side_being_turned_to(self):
        state = self.ctrl.get_ui_state()
        state.require_liveness = True
        fractions = []
        for progress in (0.0, 0.5, 1.0):
            state.liveness = LivenessSnapshot(
                phase=LivenessPhase.CHALLENGE_ACTIVE, challenge=LivenessChallengeKind.TURN_LEFT,
                total_steps=2, turn_progress=progress,
            )
            scene = describe_state(state)
            self.assertEqual(scene.hint, LEFT)
            view = CameraViewportWidget()
            view.set_scan(scene.arcs, scene.tone, scene.hint)
            fractions.append(view.lit_fraction)
        self.assertEqual(fractions[0], 0.0)
        self.assertLess(fractions[1], fractions[2])
        self.assertAlmostEqual(fractions[2], 0.5, delta=0.02)

    def test_work_duration_text(self):
        self.assertEqual(format_work_duration("08:12:30"), "8 giờ 12 phút")
        self.assertEqual(format_work_duration("00:07:00"), "7 phút")


class TestDashboardRows(unittest.TestCase):
    def test_groups_sorts_and_counts(self):
        records = [
            {"employee_id": "A", "full_name": "An", "check_in_vn": "08:00:00", "check_out_vn": "11:30:00"},
            {"employee_id": "A", "full_name": "An", "check_in_vn": "13:00:00", "check_out_vn": None},
            {"employee_id": "B", "full_name": "Bình", "check_in_vn": "22:00:00", "check_out_vn": "02:00:00"},
        ]
        rows = build_day_rows(records, {"A": "An", "B": "Bình", "C": "Chi"})
        self.assertEqual([r.employee_id for r in rows], ["A", "B", "C"])
        self.assertEqual(rows[0].spans, [(480, 690), (780, None)])
        self.assertEqual(rows[1].spans, [(1320, 1560)])
        self.assertFalse(rows[2].spans)
        self.assertEqual(axis_range(rows, 600), (420, 1560))


if __name__ == "__main__":
    unittest.main()
