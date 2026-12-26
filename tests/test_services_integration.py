"""
OLPAI Phase 0B.4 — Backend Service Layer & Integration Tests.
Uses isolated temporary Qdrant Local storage and temporary SQLite DBs. Never touches real data or webcam.
"""

import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from application.controllers.admin_controller import AdminController
from application.controllers.kiosk_controller import KioskController
from application.resources.resource_container import ResourceContainer
from application.services.attendance_service import AttendanceService
from application.services.employee_service import EmployeeService
from application.services.recognition_service import RecognitionService
from application.services.report_service import ReportService
from application.services.system_service import SystemService
from application.workers.camera_worker import CameraWorker
from application.workers.recognition_worker import RecognitionWorker
from application.workers.report_worker import ReportWorker
from core.attendance_db import AttendanceDB
from core.config import config
from core.face_detector import DetectedFace
from core.face_recognizer import FaceEmbedding
from core.pipeline import FaceRecognitionPipeline, RecognitionResult, RecognitionStatus
from core.vector_store import VectorStore, VectorStoreUnavailableError


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _fake_pipeline_factory():
    p = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)
    p._initialized = False
    p.MIN_FACE_SCORE = 0.5
    p.MIN_FACE_SIZE = 60
    p.detector = MagicMock()
    p.detector._initialized = True
    p.recognizer = MagicMock()
    p.recognizer._initialized = True
    p.store = VectorStore()

    def _init():
        if p._initialized:
            return
        p.store.initialize()
        p._initialized = True

    p.initialize = _init
    return p


class TestServicesAndIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp_dir.name)
        self.db_path = self.root / "attendance.db"
        self.qdrant_dir = self.root / "qdrant_local"
        self.data_dir = self.root / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.patches = [
            patch.object(config, "QDRANT_MODE", "local"),
            patch.object(config, "QDRANT_LOCAL_PATH", str(self.qdrant_dir)),
            patch.object(config, "QDRANT_COLLECTION", "test_svc_employees"),
            patch.object(config, "DATA_DIR", str(self.data_dir)),
            patch.object(config, "SIMILARITY_THRESHOLD", 0.5),
            patch.object(config, "AMBIGUITY_GAP", 0.05),
        ]
        for p in self.patches:
            p.start()

        self.resources = ResourceContainer(
            db_path=str(self.db_path),
            pipeline_factory=_fake_pipeline_factory,
            db_factory=lambda: AttendanceDB(str(self.db_path)),
        )
        self.resources.initialize()

    def tearDown(self):
        self.resources.shutdown()
        for p in reversed(self.patches):
            p.stop()
        self.tmp_dir.cleanup()

    def test_employee_service_register_replace_list_delete(self):
        svc = EmployeeService(self.resources)
        res = svc.register_employee("emp01", "Nguyen Van A", images=[], min_samples=2, embeddings=[_unit_vec(1), _unit_vec(2)])
        self.assertTrue(res.ok, res.message)

        lst = svc.list_employees()
        self.assertTrue(lst.ok)
        self.assertEqual(len(lst.data), 1)
        self.assertEqual(lst.data[0].employee_id, "EMP01")

        rep = svc.replace_employee("EMP01", "Nguyen Van A", images=[], min_samples=2, embeddings=[_unit_vec(3), _unit_vec(4)])
        self.assertTrue(rep.ok, rep.message)

        det = svc.get_employee_detail("EMP01")
        self.assertTrue(det.ok)
        self.assertEqual(det.data["sample_count"], 2)

        dele = svc.delete_employee("EMP01", data_dir=str(self.data_dir))
        self.assertTrue(dele.ok, dele.message)
        self.assertEqual(svc.list_employees().data, [])

    def test_recognition_service_propagates_qdrant_unavailable(self):
        rec_svc = RecognitionService(self.resources)
        face = DetectedFace(bbox=np.array([10, 10, 100, 100]), landmarks=np.zeros((5, 2)), score=0.95)
        self.resources.pipeline.detector.detect.return_value = [face]
        self.resources.pipeline.recognizer.extract_embedding.return_value = FaceEmbedding(
            embedding=_unit_vec(5), aligned_face=np.zeros((112, 112, 3), dtype=np.uint8), source_face=face
        )

        with patch.object(self.resources.pipeline.store, "match_with_status", side_effect=VectorStoreUnavailableError("down")):
            out = rec_svc.recognize_frame(np.zeros((120, 120, 3), dtype=np.uint8))
        self.assertFalse(out.ok)
        self.assertEqual(out.error_code, "QDRANT_UNAVAILABLE")

    def test_attendance_service_rules_and_verified_guard(self):
        att_svc = AttendanceService(self.resources)
        face = DetectedFace(bbox=np.array([10, 10, 100, 100]), landmarks=np.zeros((5, 2)), score=0.9)
        bad_rec = RecognitionResult(
            status=RecognitionStatus.UNKNOWN, detected_face=face, embedding=None, match=None, processing_time_ms=1.0
        )
        rejected = att_svc.check_in("EMP01", "User A", verified_recognition=bad_rec)
        self.assertFalse(rejected.ok)
        self.assertEqual(rejected.error_code, "UNVERIFIED_RECOGNITION")

        ok_ci = att_svc.check_in("EMP01", "User A")
        self.assertTrue(ok_ci.ok)
        dup_ci = att_svc.check_in("EMP01", "User A")
        self.assertFalse(dup_ci.ok)
        self.assertEqual(dup_ci.error_code, "ATTENDANCE_REJECTED")

    def test_report_service_dashboard_and_csv_export(self):
        EmployeeService(self.resources).register_employee("EMP01", "User A", images=[], min_samples=1, embeddings=[_unit_vec(6)])
        AttendanceService(self.resources).check_in("EMP01", "User A")

        rep = ReportService(self.resources)
        summary = rep.get_dashboard_summary()
        self.assertTrue(summary.ok)
        self.assertEqual(summary.data["total_employees"], 1)
        self.assertEqual(summary.data["checked_in"], 1)

        csv_path = self.root / "report.csv"
        exp = rep.export_csv(str(csv_path))
        self.assertTrue(exp.ok)
        self.assertEqual(exp.data, 1)
        self.assertTrue(csv_path.exists())

    def test_admin_and_kiosk_share_single_resource_container_and_camera_lease(self):
        admin = AdminController(self.resources)
        kiosk = KioskController(self.resources, require_liveness=False)

        # Shared single Qdrant Local owner
        self.assertIs(admin.resources.pipeline.store, kiosk.resources.pipeline.store)

        res = admin.register_employee("EMP10", "Shared User", images=[], min_samples=1, embeddings=[_unit_vec(7)])
        self.assertTrue(res.ok)
        self.assertEqual(admin.get_dashboard_summary().data["total_employees"], 1)

        # Exclusive camera lease prevents Kiosk & Enrollment conflict
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        with patch("cv2.VideoCapture", return_value=fake_cap):
            self.resources.acquire_camera("kiosk", source=0)
            with self.assertRaises(RuntimeError):
                self.resources.acquire_camera("enrollment", source=0)
            self.resources.release_camera("kiosk")

    def test_workers_start_and_stop_deterministically(self):
        rec_results = []
        face = DetectedFace(bbox=np.array([10, 10, 100, 100]), landmarks=np.zeros((5, 2)), score=0.95)
        self.resources.pipeline.detector.detect.return_value = [face]
        self.resources.pipeline.recognizer.extract_embedding.return_value = FaceEmbedding(
            embedding=_unit_vec(8), aligned_face=np.zeros((112, 112, 3), dtype=np.uint8), source_face=face
        )

        rec_worker = RecognitionWorker(
            RecognitionService(self.resources),
            on_result=lambda res, ts, seq: rec_results.append((res, seq)),
        )
        rec_worker.start()
        rec_worker.submit_frame(np.zeros((120, 120, 3), dtype=np.uint8))
        deadline = time.monotonic() + 3.0
        while not rec_results and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(rec_worker.stop(timeout=2.0))
        self.assertFalse(rec_worker.is_running)
        self.assertEqual(len(rec_results), 1)

        rep_out = []
        rep_worker = ReportWorker(ReportService(self.resources))
        t = rep_worker.run_query_async(lambda r: rep_out.append(r))
        self.assertTrue(rep_worker.wait_all(timeout=5.0))
        self.assertFalse(t.is_alive())
        self.assertEqual(len(rep_out), 1)
        self.assertTrue(rep_out[0].ok)

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.read.return_value = (True, np.zeros((64, 64, 3), dtype=np.uint8))
        frames = []
        with patch("cv2.VideoCapture", return_value=fake_cap):
            cam_worker = CameraWorker(self.resources, owner="kiosk", on_frame=lambda f, ts: frames.append(ts))
            cam_worker.start()
            deadline = time.monotonic() + 2.0
            while not frames and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(cam_worker.stop(timeout=2.0))
            self.assertFalse(cam_worker.is_running)
            self.assertIsNone(self.resources.camera_owner)

    def test_failed_init_retry_and_repeated_startup_shutdown(self):
        rc = ResourceContainer(
            db_path=str(self.db_path),
            pipeline_factory=_fake_pipeline_factory,
            db_factory=lambda: AttendanceDB(str(self.db_path)),
        )
        sys_svc = SystemService(rc)

        # Fail once on pipeline init, then retry safely
        with patch.object(VectorStore, "initialize", side_effect=RuntimeError("transient error")):
            fail_res = sys_svc.startup()
        self.assertFalse(fail_res.ok)
        self.assertFalse(rc.is_initialized)

        # Shut down primary container first so Qdrant Local lock is free for retry test
        self.resources.shutdown()

        for _ in range(2):
            ok_res = sys_svc.startup()
            self.assertTrue(ok_res.ok, ok_res.message)
            self.assertTrue(rc.is_initialized)
            shut = sys_svc.shutdown()
            self.assertTrue(shut.ok)
            self.assertFalse(rc.is_initialized)


if __name__ == "__main__":
    unittest.main()
