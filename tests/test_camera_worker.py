"""Unit tests for Phase 3 CameraWorker, RecognitionWorker, Priority Zone (40% x 55%), and fault isolation.

Runs completely isolated using temporary directories, Qdrant `:memory:`, and virtual camera mocks.
"""

import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from qdrant_client import QdrantClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from application.resources.resource_container import ResourceContainer
from application.services.models import ServiceResult
from application.services.recognition_service import RecognitionService
from application.workers.camera_worker import CameraWorker
from application.workers.kiosk_models import (
    CameraState,
    KioskFaceStatus,
    LivenessPhase,
    WorkerErrorCode,
    compute_priority_zone_rect,
)
from application.workers.recognition_worker import KioskPriorityZoneSelector, RecognitionWorker
from core.attendance_db import AttendanceDB
from core.config import config
from core.face_detector import DetectedFace
from core.face_recognizer import FaceEmbedding
from core.liveness import ChallengeType, LivenessChallenge
from core.pipeline import FaceRecognitionPipeline, FrameResult, RecognitionResult, RecognitionStatus
from core.vector_store import SearchResult, VectorStore, VectorStoreUnavailableError


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _make_recognition_result(
    bbox=(420, 320, 580, 520),
    emp_id="EMP01",
    full_name="Nguyễn Văn An",
    similarity=0.88,
    status=RecognitionStatus.RECOGNIZED,
    nose_x=500.0,
    left_eye_x=455.0,
    right_eye_x=545.0,
    error_message=None,
) -> RecognitionResult:
    landmarks = np.array(
        [
            [left_eye_x, 380.0],
            [right_eye_x, 380.0],
            [nose_x, 420.0],
            [left_eye_x + 5.0, 465.0],
            [right_eye_x - 5.0, 465.0],
        ],
        dtype=np.float32,
    )
    face = DetectedFace(
        bbox=np.array(bbox, dtype=np.float32),
        landmarks=landmarks,
        score=0.95,
    )
    match = (
        SearchResult(
            employee_id=emp_id,
            full_name=full_name,
            similarity=similarity,
            point_id="pt-1",
            payload={},
        )
        if status == RecognitionStatus.RECOGNIZED
        else None
    )
    return RecognitionResult(
        status=status,
        detected_face=face,
        embedding=_unit_vec(1) if status == RecognitionStatus.RECOGNIZED else None,
        match=match,
        processing_time_ms=8.5,
        error_message=error_message,
    )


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


class TestCameraWorker(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp_dir.name)
        self.db_path = self.root / "cam_worker.db"
        self.patches = [
            patch.object(config, "QDRANT_COLLECTION", "test_phase3_cam"),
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

    def tearDown(self):
        self.resources.shutdown()
        for p in reversed(self.patches):
            p.stop()
        self.tmp_dir.cleanup()

    def test_camera_worker_emits_mirrored_rgb_payload_and_shuts_down_cleanly(self):
        # Construct BGR image: left half pure blue (255,0,0), right half pure red (0,0,255)
        bgr = np.zeros((100, 200, 3), dtype=np.uint8)
        bgr[:, :100] = (255, 0, 0)
        bgr[:, 100:] = (0, 0, 255)

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.read.return_value = (True, bgr)

        payloads = []
        raw_frames = []
        states = []
        ready_evt = threading.Event()

        def on_payload(p):
            payloads.append(p)
            if len(payloads) >= 2:
                ready_evt.set()

        with patch("cv2.VideoCapture", return_value=fake_cap):
            worker = CameraWorker(
                self.resources,
                owner="kiosk",
                on_frame_payload=on_payload,
                on_raw_frame=lambda f, ts, seq: raw_frames.append((f.shape, ts, seq)),
                on_state_change=states.append,
                target_fps=0.0,
            )
            worker.start()
            self.assertTrue(ready_evt.wait(timeout=2.0))
            self.assertEqual(worker.state, CameraState.RUNNING)
            self.assertTrue(worker.stop(timeout=1.5))

        self.assertFalse(worker.is_running)
        self.assertEqual(worker.state, CameraState.STOPPED)
        self.assertIsNone(self.resources.camera_owner)
        fake_cap.release.assert_called()

        # Verify monotonic sequence & BGR->RGB mirrored conversion
        self.assertGreaterEqual(len(payloads), 2)
        self.assertLess(payloads[0].sequence_number, payloads[1].sequence_number)
        self.assertEqual((payloads[0].frame_w, payloads[0].frame_h), (200, 100))
        # Original right half was red (BGR 0,0,255) -> mirrored left half should be RGB (255,0,0)
        np.testing.assert_array_equal(payloads[0].frame_rgb[10, 10], np.array([255, 0, 0], dtype=np.uint8))
        # Original left half was blue (BGR 255,0,0) -> mirrored right half should be RGB (0,0,255)
        np.testing.assert_array_equal(payloads[0].frame_rgb[10, 190], np.array([0, 0, 255], dtype=np.uint8))
        self.assertIn(CameraState.RUNNING, states)
        self.assertGreaterEqual(len(raw_frames), 2)

    def test_fault_camera_open_failure_emits_structured_error_and_stops_safely(self):
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = False

        error_events = []
        err_evt = threading.Event()

        def on_err(ev):
            error_events.append(ev)
            err_evt.set()

        with patch("cv2.VideoCapture", return_value=fake_cap):
            worker = CameraWorker(
                self.resources,
                owner="kiosk",
                on_error_event=on_err,
                auto_reconnect=False,
            )
            worker.start()
            self.assertTrue(err_evt.wait(timeout=2.0))
            deadline = time.monotonic() + 1.5
            while worker.is_running and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(worker.stop(timeout=1.5))

        self.assertFalse(worker.is_running)
        self.assertIsNone(self.resources.camera_owner)
        self.assertEqual(len(error_events), 1)
        self.assertEqual(error_events[0].code, WorkerErrorCode.CAMERA_OPEN_FAILED)
        self.assertTrue(error_events[0].recoverable)

    def test_fault_camera_in_use_preserves_other_owner_lease(self):
        other_cap = MagicMock()
        other_cap.isOpened.return_value = True

        error_events = []
        err_evt = threading.Event()

        with patch("cv2.VideoCapture", return_value=other_cap):
            self.resources.acquire_camera("enrollment", source=0)
            worker = CameraWorker(
                self.resources,
                owner="kiosk",
                on_error_event=lambda ev: (error_events.append(ev), err_evt.set()),
            )
            worker.start()
            self.assertTrue(err_evt.wait(timeout=2.0))
            self.assertTrue(worker.stop(timeout=1.5))

            self.assertEqual(error_events[0].code, WorkerErrorCode.CAMERA_IN_USE)
            self.assertEqual(self.resources.camera_owner, "enrollment")
            self.resources.release_camera("enrollment")

    def test_fault_camera_disconnect_mid_stream_and_manual_reconnect(self):
        good_frame = np.zeros((120, 160, 3), dtype=np.uint8)
        failing_cap = MagicMock()
        failing_cap.isOpened.return_value = True
        failing_cap.read.side_effect = [
            (True, good_frame),
            (False, None),
            (False, None),
            (False, None),
        ]

        recovered_cap = MagicMock()
        recovered_cap.isOpened.return_value = True
        recovered_cap.read.return_value = (True, good_frame)

        errors = []
        frames = []
        err_evt = threading.Event()
        rec_evt = threading.Event()

        def on_frame(p):
            frames.append(p)
            if len(frames) >= 2:
                rec_evt.set()

        with patch("cv2.VideoCapture", side_effect=[failing_cap, recovered_cap]):
            worker = CameraWorker(
                self.resources,
                owner="kiosk",
                on_frame_payload=on_frame,
                on_error_event=lambda ev: (errors.append(ev), err_evt.set()),
                max_consecutive_read_failures=3,
                auto_reconnect=False,
                target_fps=0.0,
            )
            worker.start()
            self.assertTrue(err_evt.wait(timeout=2.0))
            self.assertEqual(errors[0].code, WorkerErrorCode.CAMERA_DISCONNECTED)
            deadline = time.monotonic() + 1.5
            while worker.is_running and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertIsNone(self.resources.camera_owner)

            # Manual reconnect succeeds on recovered camera
            worker.reconnect(timeout=1.5)
            self.assertTrue(rec_evt.wait(timeout=2.0))
            self.assertTrue(worker.stop(timeout=1.5))

        self.assertFalse(worker.is_running)
        self.assertIsNone(self.resources.camera_owner)


class TestPriorityZoneAndRecognitionWorker(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp_dir.name)
        self.db_path = self.root / "rec_worker.db"
        self.patches = [
            patch.object(config, "QDRANT_COLLECTION", "test_phase3_rec"),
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

    def tearDown(self):
        self.resources.shutdown()
        for p in reversed(self.patches):
            p.stop()
        self.tmp_dir.cleanup()

    def test_priority_zone_40x55_geometry_hysteresis_and_grace_frames(self):
        zone = compute_priority_zone_rect(1000, 1000)
        self.assertEqual(zone.as_tuple(), (300, 225, 700, 775))
        self.assertEqual(zone.width, 400)
        self.assertEqual(zone.height, 550)

        selector = KioskPriorityZoneSelector(grace_frames=2, switch_frames=3, area_ratio=1.25)

        # Face outside 40%x55% zone is NOT eligible even if huge
        outside = _make_recognition_result(bbox=(0, 0, 260, 260), emp_id="EMP_OUT", full_name="Outside")
        chosen, pz = selector.select([outside], 1000, 1000)
        self.assertIsNone(chosen)
        self.assertEqual(pz.eligible_count, 0)
        self.assertFalse(pz.grace_holding)

        # Two faces inside zone -> selects largest
        small_in = _make_recognition_result(bbox=(420, 420, 520, 520), emp_id="EMP01", full_name="Small")
        large_in = _make_recognition_result(bbox=(400, 380, 560, 540), emp_id="EMP02", full_name="Large")
        chosen, pz = selector.select([small_in, large_in], 1000, 1000)
        self.assertEqual(chosen.employee_id, "EMP02")
        self.assertEqual(pz.eligible_count, 2)

        # Hysteresis: EMP01 becomes larger -> requires 3 consecutive frames to switch
        bigger_emp1 = _make_recognition_result(bbox=(380, 350, 620, 590), emp_id="EMP01", full_name="Bigger")
        self.assertEqual(selector.select([bigger_emp1, large_in], 1000, 1000)[0].employee_id, "EMP02")
        self.assertEqual(selector.select([bigger_emp1, large_in], 1000, 1000)[0].employee_id, "EMP02")
        self.assertEqual(selector.select([bigger_emp1, large_in], 1000, 1000)[0].employee_id, "EMP01")

        # Grace frames: transient empty frames hold selection for 2 frames, then clear on frame 3
        c1, pz1 = selector.select([], 1000, 1000)
        self.assertIsNone(c1)
        self.assertTrue(pz1.grace_holding)
        self.assertEqual(pz1.selected_employee_id, "EMP01")

        c2, pz2 = selector.select([], 1000, 1000)
        self.assertIsNone(c2)
        self.assertTrue(pz2.grace_holding)

        c3, pz3 = selector.select([], 1000, 1000)
        self.assertIsNone(c3)
        self.assertFalse(pz3.grace_holding)
        self.assertIsNone(pz3.selected_employee_id)

    def test_recognition_worker_liveness_8s_timeout_and_per_face_isolation(self):
        rec_svc = RecognitionService(self.resources)
        liveness = LivenessChallenge(timeout_sec=8.0, mirrored_input=False)
        worker = RecognitionWorker(rec_svc, liveness=liveness, liveness_timeout_sec=8.0)

        ok_face = _make_recognition_result(bbox=(420, 320, 580, 520), emp_id="EMP01", full_name="Trần Thị Bình")
        err_face = _make_recognition_result(
            bbox=(50, 50, 150, 150),
            status=RecognitionStatus.ERROR,
            error_message="align failed",
        )
        fr = FrameResult(results=[ok_face, err_face], frame_time_ms=14.0, face_count=2)

        with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_LEFT):
            pkt1 = worker.evaluate_service_result(
                ServiceResult.success(fr),
                frame_w=1000,
                frame_h=1000,
                captured_at=100.0,
                sequence_number=1,
                now=100.0,
            )
            self.assertEqual(pkt1.error_code, WorkerErrorCode.NONE)
            self.assertEqual(len(pkt1.faces), 2)
            self.assertEqual(pkt1.faces[0].status, KioskFaceStatus.RECOGNIZED)
            self.assertTrue(pkt1.faces[0].is_selected)
            self.assertEqual(pkt1.faces[1].status, KioskFaceStatus.ERROR)
            self.assertEqual(pkt1.liveness.phase, LivenessPhase.CHALLENGE_ACTIVE)
            self.assertFalse(pkt1.liveness.passed)

            # Exceed 8-second timeout -> LivenessPhase.TIMED_OUT
            pkt_timeout = worker.evaluate_service_result(
                ServiceResult.success(fr),
                frame_w=1000,
                frame_h=1000,
                captured_at=108.5,
                sequence_number=2,
                now=108.5,
            )
            self.assertEqual(pkt_timeout.liveness.phase, LivenessPhase.TIMED_OUT)
            self.assertTrue(pkt_timeout.liveness.timed_out)
            self.assertFalse(pkt_timeout.liveness.passed)

    def test_fault_qdrant_unavailable_isolated_and_safe_shutdown(self):
        face = DetectedFace(
            bbox=np.array([420, 320, 580, 520], dtype=np.float32),
            landmarks=np.zeros((5, 2), dtype=np.float32),
            score=0.95,
        )
        self.resources.pipeline.detector.detect.return_value = [face]
        self.resources.pipeline.recognizer.extract_embedding.return_value = FaceEmbedding(
            embedding=_unit_vec(9),
            aligned_face=np.zeros((112, 112, 3), dtype=np.uint8),
            source_face=face,
        )

        packets = []
        errors = []
        done_evt = threading.Event()

        def on_packet(pkt):
            packets.append(pkt)
            done_evt.set()

        rec_svc = RecognitionService(self.resources)
        worker = RecognitionWorker(
            rec_svc,
            on_packet=on_packet,
            on_error_event=errors.append,
        )

        with patch.object(
            self.resources.pipeline.store,
            "match_with_status",
            side_effect=VectorStoreUnavailableError("qdrant connection lost"),
        ):
            worker.start()
            worker.submit_frame(np.zeros((720, 1280, 3), dtype=np.uint8), captured_at=time.time(), sequence_number=1)
            self.assertTrue(done_evt.wait(timeout=2.0))
            self.assertTrue(worker.stop(timeout=1.5))

        self.assertFalse(worker.is_running)
        self.assertEqual(len(packets), 1)
        self.assertEqual(packets[0].error_code, WorkerErrorCode.QDRANT_UNAVAILABLE)
        self.assertEqual(packets[0].faces[0].status, KioskFaceStatus.QDRANT_UNAVAILABLE)
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].code, WorkerErrorCode.QDRANT_UNAVAILABLE)


if __name__ == "__main__":
    unittest.main()
