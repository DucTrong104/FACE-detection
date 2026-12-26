"""
OLPAI Phase 5/QA — Additional failure-mode tests (Qdrant disconnect & camera drop).

Covers Definition of Done edge cases not already tested in test_camera_worker.py
and test_services_integration.py:
  1. VectorStore server mode startup failure leaves store uninitialized.
  2. EmployeeService returns ServiceResult(ok=False) when Qdrant disconnects.
  3. CameraWorker auto-reconnect exhausts retries, releases lease, stops cleanly.
  4. CameraWorker handles cap.read() raising an exception mid-stream.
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
from application.services.employee_service import EmployeeService
from application.workers.camera_worker import CameraWorker
from application.workers.kiosk_models import CameraState, WorkerErrorCode
from core.attendance_db import AttendanceDB
from core.config import config
from core.pipeline import FaceRecognitionPipeline
from core.vector_store import VectorStore, VectorStoreUnavailableError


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


class TestQdrantFailureModes(unittest.TestCase):
    def test_server_mode_unreachable_leaves_store_uninitialized(self):
        store = VectorStore()
        fake_client = MagicMock()
        fake_client.get_collections.side_effect = ConnectionError("connection refused")

        with (
            patch.object(config, "QDRANT_MODE", "server"),
            patch.object(config, "QDRANT_HOST", "127.0.0.1"),
            patch.object(config, "QDRANT_PORT", 6333),
            patch.object(config, "QDRANT_URL", ""),
            patch("qdrant_client.QdrantClient", return_value=fake_client),
        ):
            with self.assertRaises(VectorStoreUnavailableError):
                store.initialize()

        self.assertFalse(store._initialized)

    def test_employee_service_handles_qdrant_disconnect_gracefully(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            db_path = root / "emp_fail.db"
            with (
                patch.object(config, "QDRANT_COLLECTION", "test_fail_emp"),
                patch.object(config, "DATA_DIR", str(root)),
            ):
                resources = ResourceContainer(
                    db_path=str(db_path),
                    pipeline_factory=_make_memory_pipeline,
                    db_factory=lambda: AttendanceDB(str(db_path)),
                )
                resources.initialize()
                try:
                    svc = EmployeeService(resources)
                    with patch.object(
                        resources.pipeline.store,
                        "get_all_employees",
                        side_effect=VectorStoreUnavailableError("qdrant dropped"),
                    ):
                        res = svc.list_employees()
                    self.assertFalse(res.ok)
                    self.assertTrue(len(res.message) > 0)
                finally:
                    resources.shutdown()


class TestCameraFailureModes(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp_dir.name)
        self.db_path = self.root / "cam_fail.db"
        self.patches = [
            patch.object(config, "QDRANT_COLLECTION", "test_fail_cam"),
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

    def test_camera_auto_reconnect_exhaustion_releases_lease(self):
        broken_cap = MagicMock()
        broken_cap.isOpened.return_value = False

        states = []
        errors = []
        done_evt = threading.Event()

        def on_state(st):
            states.append(st)
            if st == CameraState.ERROR:
                done_evt.set()

        with patch("cv2.VideoCapture", return_value=broken_cap):
            worker = CameraWorker(
                self.resources,
                owner="kiosk",
                on_state_change=on_state,
                on_error_event=errors.append,
                auto_reconnect=True,
                reconnect_interval_sec=0.05,
                max_reconnect_attempts=2,
            )
            worker.start()
            self.assertTrue(done_evt.wait(timeout=2.0))
            self.assertTrue(worker.stop(timeout=1.5))

        self.assertIn(CameraState.RECONNECTING, states)
        self.assertIn(CameraState.ERROR, states)
        # 1 initial attempt + 2 retries = 3 error events
        self.assertEqual(len(errors), 3)
        self.assertTrue(all(e.code == WorkerErrorCode.CAMERA_OPEN_FAILED for e in errors))
        self.assertIsNone(self.resources.camera_owner)

    def test_camera_read_exception_triggers_disconnect_without_crash(self):
        exploding_cap = MagicMock()
        exploding_cap.isOpened.return_value = True
        exploding_cap.read.side_effect = RuntimeError("USB device removed")

        errors = []
        err_evt = threading.Event()

        def on_err(ev):
            errors.append(ev)
            err_evt.set()

        with patch("cv2.VideoCapture", return_value=exploding_cap):
            worker = CameraWorker(
                self.resources,
                owner="kiosk",
                on_error_event=on_err,
                max_consecutive_read_failures=2,
                auto_reconnect=False,
                target_fps=0.0,
            )
            worker.start()
            self.assertTrue(err_evt.wait(timeout=2.0))
            self.assertTrue(worker.stop(timeout=1.5))

        self.assertEqual(errors[0].code, WorkerErrorCode.CAMERA_DISCONNECTED)
        self.assertFalse(worker.is_running)
        self.assertIsNone(self.resources.camera_owner)


if __name__ == "__main__":
    unittest.main()
