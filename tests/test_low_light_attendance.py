"""Unit, pipeline, anti-spoof security, low-FPS resilience, and headless Kiosk UI tests for low-light attendance."""

import ast
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from qdrant_client import QdrantClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from PySide6.QtWidgets import QApplication

from application.controllers.kiosk_controller import KioskController
from application.resources.resource_container import ResourceContainer
from application.services.models import ServiceResult
from application.workers.kiosk_models import (
    AttendanceAction,
    AttendanceBlockReason,
    AttendanceFeedbackStatus,
    CameraFramePayload,
    CameraState,
    CancelReason,
    KioskLightingStatus,
    KioskSessionState,
    KioskUIState,
    LivenessPhase,
    LivenessSnapshot,
)
from application.workers.recognition_worker import KioskPriorityZoneSelector
from core.attendance_db import AttendanceDB
from core.config import config
from core.face_detector import DetectedFace
from core.liveness import ChallengeType, LivenessChallenge
from core.low_light import (
    LightingCondition,
    assess_face_lighting,
    enhance_low_light_frame,
    estimate_ambient_luma,
)
from core.pipeline import FaceRecognitionPipeline, FrameResult, RecognitionResult, RecognitionStatus
from core.vector_store import SearchResult, VectorStore
from ui.kiosk.kiosk_window import KioskWindow
from ui.kiosk.presentation import (
    describe_state,
    format_block_reason,
    format_lighting_status,
)


def _make_textured_frame(scale: float = 1.0, noise_std: float = 2.0, blur_ksize: int = 0, seed: int = 7) -> np.ndarray:
    """Create a synthetic in-memory 480x640 portrait BGR frame with realistic skin/background gradients."""
    rng = np.random.default_rng(seed)
    h, w = 480, 640
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = 100.0 + 25.0 * np.sin(xx / 45.0)
    img[:, :, 1] = 118.0 + 20.0 * np.cos(yy / 40.0)
    img[:, :, 2] = 132.0 + 18.0 * np.sin((xx + yy) / 55.0)
    img_u8 = np.clip(img, 0, 255).astype(np.uint8)
    cv2.ellipse(img_u8, (320, 240), (75, 95), 0, 0, 360, (145, 175, 215), -1)
    cv2.ellipse(img_u8, (292, 215), (12, 6), 0, 0, 360, (235, 235, 240), -1)
    cv2.ellipse(img_u8, (348, 215), (12, 6), 0, 0, 360, (235, 235, 240), -1)
    cv2.circle(img_u8, (292, 215), 5, (35, 35, 40), -1)
    cv2.circle(img_u8, (348, 215), 5, (35, 35, 40), -1)
    cv2.ellipse(img_u8, (320, 255), (10, 18), 0, 0, 360, (125, 150, 190), -1)
    cv2.ellipse(img_u8, (320, 290), (22, 6), 0, 0, 360, (100, 108, 168), -1)
    scaled = img_u8.astype(np.float32) * scale
    if noise_std > 0:
        scaled += rng.normal(0.0, noise_std, scaled.shape).astype(np.float32)
    out = np.clip(scaled, 0, 255).astype(np.uint8)
    if blur_ksize >= 3:
        out = cv2.GaussianBlur(out, (blur_ksize, blur_ksize), 0)
    return out


def _make_landmarks(yaw: float, cx: float = 500.0, eye_sep: float = 90.0) -> np.ndarray:
    lx = cx - eye_sep / 2.0
    rx = cx + eye_sep / 2.0
    nx = cx + eye_sep * yaw
    return np.array(
        [
            [lx, 360.0],
            [rx, 360.0],
            [nx, 400.0],
            [lx + 8.0, 445.0],
            [rx - 8.0, 445.0],
        ],
        dtype=np.float32,
    )


def _make_rec_result(
    bbox=(420, 300, 580, 500),
    emp_id="EMP01",
    full_name="Nguyễn Văn Anh",
    similarity=0.88,
    status=RecognitionStatus.RECOGNIZED,
    yaw=0.0,
    real_score=None,
    lighting=LightingCondition.NORMAL,
    roi_luma=None,
) -> RecognitionResult:
    cx = (bbox[0] + bbox[2]) / 2.0
    df = DetectedFace(
        bbox=np.array(bbox, dtype=np.float32),
        landmarks=_make_landmarks(yaw=yaw, cx=cx),
        score=0.92,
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
        embedding=np.ones(512, dtype=np.float32) / np.sqrt(512.0) if status == RecognitionStatus.RECOGNIZED else None,
        match=match,
        processing_time_ms=15.0,
        real_score=real_score,
        lighting_condition=lighting,
        roi_luma=roi_luma,
    )


class TestLowLightPreprocessing(unittest.TestCase):
    BBOX = (245, 145, 395, 335)

    def test_normal_light_frame_passes_through_untouched(self):
        normal = _make_textured_frame(scale=1.0, noise_std=2.0)
        amb_y, _ = estimate_ambient_luma(normal)
        self.assertGreater(amb_y, 90.0)

        out, enhanced, out_y = enhance_low_light_frame(normal)
        self.assertFalse(enhanced)
        self.assertIs(out, normal)
        self.assertAlmostEqual(out_y, amb_y, delta=0.5)

        metrics = assess_face_lighting(normal, self.BBOX)
        self.assertEqual(metrics.condition, LightingCondition.NORMAL)

    def test_dark_and_noisy_frames_recover_luma_without_amplifying_pitch_black(self):
        dark = _make_textured_frame(scale=0.25, noise_std=7.0)
        raw_metrics = assess_face_lighting(dark, self.BBOX)
        self.assertEqual(raw_metrics.condition, LightingCondition.LOW_LIGHT)
        self.assertLess(raw_metrics.roi_luma, 55.0)

        enh, was_enh, out_y = enhance_low_light_frame(dark)
        self.assertTrue(was_enh)
        self.assertGreater(out_y, raw_metrics.ambient_luma + 25.0)
        self.assertLess(out_y, 150.0)  # gentle, never blown out

        # Pitch-black frame must NOT be enhanced and must classify as TOO_DARK
        pitch_black = np.full((480, 640, 3), 4, dtype=np.uint8)
        out_pb, enh_pb, _ = enhance_low_light_frame(pitch_black)
        self.assertFalse(enh_pb)
        self.assertIs(out_pb, pitch_black)
        pb_metrics = assess_face_lighting(pitch_black, self.BBOX)
        self.assertEqual(pb_metrics.condition, LightingCondition.TOO_DARK)

    def test_blurry_and_glare_conditions_are_classified(self):
        blurry_dark = _make_textured_frame(scale=0.30, noise_std=0.0, blur_ksize=19)
        m_blur = assess_face_lighting(blurry_dark, self.BBOX)
        self.assertEqual(m_blur.condition, LightingCondition.BLURRY)

        glare = np.full((480, 640, 3), 252, dtype=np.uint8)
        m_glare = assess_face_lighting(glare, self.BBOX)
        self.assertEqual(m_glare.condition, LightingCondition.GLARE)

    def test_pipeline_keeps_arcface_on_raw_frame_and_enhances_detector_and_antispoof(self):
        dark = _make_textured_frame(scale=0.25, noise_std=5.0)
        pipe = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)
        pipe._initialized = True
        pipe.MIN_FACE_SCORE = 0.6
        pipe.MIN_FACE_SIZE = 60
        pipe._last_light_log_state = None
        pipe._last_light_log_ts = 0.0

        seen = {}

        def _fake_detect(img, min_face_size=60, raise_on_error=True):
            seen["detect_img"] = img
            return [DetectedFace(bbox=np.array(self.BBOX, dtype=int), landmarks=_make_landmarks(0.0, 320.0), score=0.88)]

        def _fake_embed(img, face):
            seen["arcface_img"] = img
            return MagicMock(embedding=np.ones(512, dtype=np.float32), aligned_face=np.zeros((112, 112, 3), np.uint8))

        def _fake_antispoof(img, bbox):
            seen["antispoof_img"] = img
            return 0.72

        pipe.detector = MagicMock(detect=_fake_detect)
        pipe.recognizer = MagicMock(extract_embedding=_fake_embed)
        pipe.store = MagicMock()
        pipe.store.match_with_status.return_value = (
            SearchResult("EMP01", "Nguyễn Văn Anh", 0.85, "p1", {}),
            "recognized",
        )
        pipe.antispoof = MagicMock(real_score=_fake_antispoof)

        fr = pipe.process_frame(dark)
        self.assertTrue(fr.low_light_enhanced)
        self.assertEqual(fr.lighting_condition, LightingCondition.LOW_LIGHT)
        # Critical security/accuracy invariant: ArcFace receives untouched raw frame
        self.assertIs(seen["arcface_img"], dark)
        # SCRFD and MiniFASNet receive the enhanced frame under low light
        self.assertIsNot(seen["detect_img"], dark)
        self.assertIs(seen["antispoof_img"], seen["detect_img"])
        self.assertEqual(fr.results[0].real_score, 0.72)


class TestLowLightLivenessAndSecurity(unittest.TestCase):
    BBOX = np.array([420.0, 300.0, 580.0, 500.0])

    def test_low_light_noisy_landmarks_complete_challenge_without_false_wrong_turn(self):
        lc = LivenessChallenge(timeout_sec=12.0, required_steps=2, real_score_threshold=0.5)
        with patch("core.liveness.random.choice", side_effect=[ChallengeType.TURN_LEFT, ChallengeType.TURN_RIGHT]):
            # Centered with slight noise, then a single noisy negative spike (must NOT trigger wrong_turn),
            # then intentional LEFT turn -> return center -> RIGHT turn -> pass with bounded low-light score 0.43
            yaws_step1 = [0.0, 0.02, -0.01, -0.22, 0.01, 0.18, 0.24]
            t = 0.0
            st = None
            for y in yaws_step1:
                st = lc.update(
                    "E1", _make_landmarks(y), self.BBOX, 720,
                    now=t, real_score=0.43, lighting_condition=LightingCondition.LOW_LIGHT, roi_luma=34.0,
                )
                t += 0.20
                self.assertFalse(st.wrong_turn, f"Single noisy spike triggered wrong_turn at y={y}")
                self.assertFalse(st.locked)

            # Return to center, then turn RIGHT
            for y in [0.04, 0.01, -0.18, -0.26]:
                st = lc.update(
                    "E1", _make_landmarks(y), self.BBOX, 720,
                    now=t, real_score=0.43, lighting_condition=LightingCondition.LOW_LIGHT, roi_luma=34.0,
                )
                t += 0.20
            self.assertTrue(st.passed)
            self.assertFalse(st.spoof_suspected)

    def test_pitch_black_and_static_spoof_are_strictly_rejected(self):
        # 1. Pitch-black frame never passes even if landmarks move
        lc_dark = LivenessChallenge(timeout_sec=12.0, required_steps=1, real_score_threshold=0.5)
        with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_LEFT):
            for i, y in enumerate([0.0, 0.0, 0.28]):
                st = lc_dark.update(
                    "E1", _make_landmarks(y), self.BBOX, 720,
                    now=i * 0.25, real_score=0.95, lighting_condition=LightingCondition.TOO_DARK, roi_luma=8.0,
                )
            self.assertFalse(st.passed)
            self.assertTrue(st.too_dark)

        # 2. Static photo spoof (no head turn) never passes in low light
        lc_static = LivenessChallenge(timeout_sec=12.0, required_steps=1, real_score_threshold=0.5)
        with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_LEFT):
            for i in range(15):
                st = lc_static.update(
                    "E1", _make_landmarks(0.0), self.BBOX, 720,
                    now=i * 0.25, real_score=0.85, lighting_condition=LightingCondition.LOW_LIGHT, roi_luma=35.0,
                )
            self.assertFalse(st.passed)

        # 3. Low passive score spoof (e.g. phone screen replay real_score=0.18) still rejected even in LOW_LIGHT
        lc_spoof = LivenessChallenge(timeout_sec=12.0, required_steps=1, real_score_threshold=0.5)
        with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_LEFT):
            for i, y in enumerate([0.0, 0.0, 0.0, 0.26, 0.0]):
                st = lc_spoof.update(
                    "E1", _make_landmarks(y), self.BBOX, 720,
                    now=i * 0.25, real_score=0.18, lighting_condition=LightingCondition.LOW_LIGHT, roi_luma=30.0,
                )
            self.assertFalse(st.passed)
            self.assertTrue(st.spoof_suspected)

    def test_mirrored_vs_unflipped_direction_preserved_under_low_light(self):
        for mirrored, expected_sign in ((False, 1.0), (True, -1.0)):
            lc = LivenessChallenge(timeout_sec=12.0, required_steps=1, mirrored_input=mirrored)
            with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_LEFT):
                lc.update("E1", _make_landmarks(0.0), self.BBOX, 720, now=0.0, lighting_condition="low_light")
                st = lc.update(
                    "E1", _make_landmarks(0.25 * expected_sign), self.BBOX, 720,
                    now=0.25, lighting_condition="low_light",
                )
                self.assertTrue(st.passed)


class TestLowFpsResilienceAndKioskUX(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp_dir.name)
        self.db_path = self.root / "low_light_test.db"
        self.patches = [
            patch.object(config, "QDRANT_MODE", "memory"),
            patch.object(config, "QDRANT_COLLECTION", "test_low_light"),
            patch.object(config, "DATA_DIR", str(self.root)),
            patch.object(config, "SYNC_ENABLED", False),
        ]
        for p in self.patches:
            p.start()

        def _make_pipe():
            store = VectorStore()
            store._client = QdrantClient(":memory:")
            store._ensure_collection()
            store._initialized = True
            pipe = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)
            pipe._initialized = True
            pipe.MIN_FACE_SCORE = 0.6
            pipe.MIN_FACE_SIZE = 60
            pipe.detector = MagicMock()
            pipe.recognizer = MagicMock()
            pipe.store = store
            pipe.antispoof = None
            return pipe

        self.resources = ResourceContainer(
            db_path=str(self.db_path),
            pipeline_factory=_make_pipe,
            db_factory=lambda: AttendanceDB(str(self.db_path)),
        )
        self.resources.initialize()

    def tearDown(self):
        self.resources.shutdown()
        for p in reversed(self.patches):
            p.stop()
        self.tmp_dir.cleanup()

    def _feed(self, ctrl, faces, ts, seq, now=None, lighting=LightingCondition.LOW_LIGHT, amb_y=32.0, roi_y=36.0):
        fr = FrameResult(
            results=faces,
            frame_time_ms=180.0,
            face_count=len(faces),
            lighting_condition=lighting,
            ambient_luma=amb_y,
            roi_luma=roi_y,
            low_light_enhanced=(lighting == LightingCondition.LOW_LIGHT),
        )
        pkt = ctrl.recognition_worker.evaluate_service_result(
            ServiceResult.success(fr), 1000, 1000, ts, seq, now=ts,
        )
        accepted = ctrl.handle_recognition_packet(pkt, now=now if now is not None else ts)
        return pkt, accepted

    @patch.multiple("core.liveness.LivenessChallenge", OBSERVE_SEC=(0.0, 0.0), MIN_REACTION_SEC=0.0)
    def test_low_fps_and_mild_bbox_jitter_complete_pending_confirm_while_real_loss_cancels(self):
        ctrl = KioskController(
            self.resources,
            require_liveness=True,
            liveness_steps=1,
            max_stale_sec=1.5,
            min_iou=0.25,
            liveness_timeout_sec=12.0,
        )
        self.addCleanup(ctrl.shutdown)
        ctrl._on_camera_state_change(CameraState.RUNNING)

        cancelled = []
        ctrl.signals.confirmation_cancelled.connect(cancelled.append)

        with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_LEFT):
            # Simulate 5 FPS cadence (dt = 0.20s) in low light with mild bbox jitter
            seq = 0
            ts = 100.0
            for yaw, dx in [(0.0, 0), (0.01, 4), (-0.01, -5), (0.24, 6), (0.0, -3)]:
                seq += 1
                face = _make_rec_result(
                    bbox=(420 + dx, 300, 580 + dx, 500),
                    yaw=yaw,
                    real_score=0.44,
                    lighting=LightingCondition.LOW_LIGHT,
                    roi_luma=36.0,
                )
                self._feed(ctrl, [face], ts=ts, seq=seq, now=ts + 0.35)
                ts += 0.20

            state = ctrl.get_ui_state()
            self.assertEqual(state.liveness.phase, LivenessPhase.PASSED)
            self.assertTrue(state.can_check_in)
            self.assertEqual(state.lighting_status, KioskLightingStatus.LOW_LIGHT)
            self.assertEqual(state.block_reason, AttendanceBlockReason.NONE)

            # Request intent -> PENDING_CONFIRM
            self.assertTrue(ctrl.request_attendance_intent(AttendanceAction.CHECK_IN, now=ts))

            # Mild bbox jitter + low-FPS slight processing lag (1.75s < adaptive low-FPS window) does NOT cancel
            seq += 1
            jittered = _make_rec_result(
                bbox=(432, 306, 592, 506),
                yaw=0.0,
                real_score=0.41,  # within pass hysteresis
                lighting=LightingCondition.LOW_LIGHT,
                roi_luma=36.0,
            )
            _, accepted = self._feed(ctrl, [jittered], ts=ts, seq=seq, now=ts + 1.75)
            self.assertTrue(accepted)
            self.assertEqual(ctrl.get_ui_state().session_state, KioskSessionState.PENDING_CONFIRM)
            self.assertEqual(cancelled, [])

            # Confirm succeeds and commits to temporary SQLite
            res = ctrl.confirm_attendance(now=ts + 1.80)
            self.assertTrue(res.ok, res.message)
            self.assertEqual(ctrl.get_ui_state().feedback.status, AttendanceFeedbackStatus.SUCCESS)

            # Genuine face loss or identity swap during PENDING_CONFIRM STILL cancels immediately
            ctrl_no_liv = KioskController(self.resources, require_liveness=False, max_stale_sec=1.5)
            self.addCleanup(ctrl_no_liv.shutdown)
            ctrl_no_liv._on_camera_state_change(CameraState.RUNNING)
            cancelled2 = []
            ctrl_no_liv.signals.confirmation_cancelled.connect(cancelled2.append)
            f1 = _make_rec_result(emp_id="EMP01", lighting=LightingCondition.LOW_LIGHT, roi_luma=35.0)
            f2 = _make_rec_result(emp_id="EMP02", full_name="Khác", lighting=LightingCondition.LOW_LIGHT, roi_luma=35.0)
            self._feed(ctrl_no_liv, [f1], ts=200.0, seq=1)
            self.assertTrue(ctrl_no_liv.request_attendance_intent(AttendanceAction.CHECK_IN, now=200.1))
            self._feed(ctrl_no_liv, [f2], ts=200.3, seq=2)
            self.assertEqual(cancelled2[-1], CancelReason.IDENTITY_CHANGED)

            self._feed(ctrl_no_liv, [f1], ts=201.0, seq=3)
            self.assertTrue(ctrl_no_liv.request_attendance_intent(AttendanceAction.CHECK_IN, now=201.1))
            self._feed(ctrl_no_liv, [], ts=201.3, seq=4)
            self.assertEqual(cancelled2[-1], CancelReason.FACE_LOST)

    def test_turned_head_tracking_under_low_light_and_rejection_of_distant_face(self):
        sel = KioskPriorityZoneSelector(grace_frames=3)
        f_center = _make_rec_result(bbox=(420, 300, 580, 500), emp_id="EMP01")
        chosen, _ = sel.select([f_center], 1000, 1000, now=1.0, track_turned_face=True, low_light=True)
        self.assertIsNotNone(chosen)

        # Moderate shift during head turn (IoU ~ 0.36) -> tracked under low light
        f_turned = _make_rec_result(bbox=(495, 300, 655, 500), emp_id="EMP01", status=RecognitionStatus.LOW_QUALITY)
        _, pz = sel.select([f_turned], 1000, 1000, now=1.25, track_turned_face=True, low_light=True)
        self.assertTrue(pz.grace_holding)
        self.assertIsNotNone(sel.tracked_face)

        # Distant face (IoU = 0) -> NOT tracked
        f_far = _make_rec_result(bbox=(50, 50, 190, 210), emp_id="EMP01", status=RecognitionStatus.UNKNOWN)
        sel.select([f_far], 1000, 1000, now=1.5, track_turned_face=True, low_light=True)
        self.assertIsNone(sel.tracked_face)

    def test_vietnamese_presentation_and_fill_light_hysteresis_without_flicker(self):
        # Verify Vietnamese enum labels
        self.assertIn("Ánh sáng yếu", format_lighting_status(KioskLightingStatus.LOW_LIGHT)[0])
        self.assertIn("Quá tối", format_lighting_status(KioskLightingStatus.TOO_DARK)[0])
        self.assertIn("nhòe", format_lighting_status(KioskLightingStatus.BLURRY)[0])
        self.assertIn("chói", format_lighting_status(KioskLightingStatus.GLARE)[0])

        snap_dark = LivenessSnapshot(phase=LivenessPhase.TOO_DARK, too_dark=True)
        dark_scene = describe_state(
            KioskUIState(
                camera_state=CameraState.RUNNING,
                session_state=KioskSessionState.TRACKING,
                liveness=snap_dark,
                lighting_status=KioskLightingStatus.TOO_DARK,
                require_liveness=True,
            )
        )
        self.assertIn("Quá tối", dark_scene.headline)
        self.assertEqual(dark_scene.tone, "bad")
        self.assertIn("Quá tối", format_block_reason(AttendanceBlockReason.TOO_DARK, snap_dark, True))

        low_scene = describe_state(
            KioskUIState(
                camera_state=CameraState.RUNNING,
                session_state=KioskSessionState.IDLE,
                lighting_status=KioskLightingStatus.LOW_LIGHT,
            )
        )
        self.assertIn("Ánh sáng yếu", low_scene.detail)
        self.assertEqual(low_scene.tone, "warn")

        # Verify KioskWindow fill-light hysteresis & manual toggle offscreen
        ctrl = KioskController(self.resources, require_liveness=True, liveness_steps=1)
        win = KioskWindow(ctrl, auto_start_on_show=False)
        win.resize(1000, 640)
        self.addCleanup(win.close)
        ctrl._on_camera_state_change(CameraState.RUNNING)

        # Feed 3 LOW_LIGHT packets (< ON streak=4) -> still OFF (no premature trigger)
        for i in range(1, 4):
            self._feed(ctrl, [_make_rec_result(lighting=LightingCondition.LOW_LIGHT, roi_luma=35.0)], ts=10.0 + i * 0.2, seq=i)
            self._app.processEvents()
        self.assertFalse(win.fill_light_active)

        # 4th LOW_LIGHT packet -> activates fill-light smoothly
        self._feed(ctrl, [_make_rec_result(lighting=LightingCondition.LOW_LIGHT, roi_luma=35.0)], ts=10.8, seq=4)
        self._app.processEvents()
        self.assertTrue(win.fill_light_active)
        self.assertFalse(win.lighting_badge.isHidden())
        self.assertIn("Ánh sáng yếu", win.lighting_badge.text())

        # Render offscreen with fill-light ON to confirm no QPainter errors
        frame_rgb = np.full((480, 640, 3), 25, dtype=np.uint8)
        win.camera_view.update_frame(CameraFramePayload(frame_rgb, 640, 480, 10.8, 4))
        pixmap = win.camera_view.grab()
        self.assertFalse(pixmap.isNull())

        # 5 NORMAL packets (< OFF streak=10) -> stays ON (hysteresis prevents flickering)
        for i in range(5, 10):
            self._feed(ctrl, [_make_rec_result(lighting=LightingCondition.NORMAL, roi_luma=120.0)], ts=11.0 + i * 0.2, seq=i, lighting=LightingCondition.NORMAL, amb_y=120.0, roi_y=120.0)
            self._app.processEvents()
        self.assertTrue(win.fill_light_active)

        # 5 more NORMAL packets (total 10 consecutive) -> cleanly turns OFF
        for i in range(10, 15):
            self._feed(ctrl, [_make_rec_result(lighting=LightingCondition.NORMAL, roi_luma=120.0)], ts=11.0 + i * 0.2, seq=i, lighting=LightingCondition.NORMAL, amb_y=120.0, roi_y=120.0)
            self._app.processEvents()
        self.assertFalse(win.fill_light_active)

        # Manual toggle overrides immediately
        win.fill_light_btn.click()
        self._app.processEvents()
        self.assertTrue(win.fill_light_active)
        win.fill_light_btn.click()
        self._app.processEvents()
        self.assertFalse(win.fill_light_active)

    def test_ui_kiosk_and_admin_have_zero_forbidden_imports(self):
        forbidden = {"cv2", "onnxruntime", "sqlite3", "qdrant_client", "core"}
        for folder in (BASE_DIR / "ui" / "kiosk", BASE_DIR / "ui" / "admin"):
            for py_file in folder.rglob("*.py"):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertNotIn(alias.name.split(".")[0], forbidden, f"{py_file}: import {alias.name}")
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        self.assertNotIn(node.module.split(".")[0], forbidden, f"{py_file}: from {node.module}")


if __name__ == "__main__":
    unittest.main()
