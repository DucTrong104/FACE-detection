"""
OLPAI Phase 0B.1 — Regression tests for Qdrant error propagation,
ONNX initialization safety, Qdrant client lifecycle, and SQLite WAL mode.
"""

import sqlite3
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.attendance_db import AttendanceDB
from core.config import config
from core.face_detector import DetectedFace, FaceDetector
from core.face_recognizer import FaceEmbedding, FaceRecognizer
from core.pipeline import FaceRecognitionPipeline, RecognitionStatus
from core.vector_store import VectorStore, VectorStoreUnavailableError
import scripts.admin_dashboard as admin_dashboard


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


class TestQdrantErrorPropagation(unittest.TestCase):
    def setUp(self):
        from qdrant_client import QdrantClient

        self.patch_coll = patch.object(config, "QDRANT_COLLECTION", "test_p0b1_employees")
        self.patch_thresh = patch.object(config, "SIMILARITY_THRESHOLD", 0.5)
        self.patch_gap = patch.object(config, "AMBIGUITY_GAP", 0.05)
        self.patch_coll.start()
        self.patch_thresh.start()
        self.patch_gap.start()

        self.store = VectorStore()
        self.store._client = QdrantClient(":memory:")
        self.store._ensure_collection()
        self.store._initialized = True

        self.pipeline = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)
        self.pipeline._initialized = True
        self.pipeline.MIN_FACE_SCORE = 0.5
        self.pipeline.MIN_FACE_SIZE = 60
        self.pipeline.store = self.store
        self.pipeline.detector = MagicMock()
        self.pipeline.recognizer = MagicMock()

        self.face = DetectedFace(
            bbox=np.array([10, 10, 120, 120]),
            landmarks=np.zeros((5, 2), dtype=np.float32),
            score=0.95,
        )
        self.frame = np.zeros((200, 200, 3), dtype=np.uint8)
        self.pipeline.detector.detect.return_value = [self.face]

    def tearDown(self):
        self.store.close()
        self.patch_gap.stop()
        self.patch_thresh.stop()
        self.patch_coll.stop()

    def test_successful_search_no_results_is_unknown(self):
        q_emb = _unit_vec(1)
        self.assertEqual(self.store.search(q_emb), [])

        self.pipeline.recognizer.extract_embedding.return_value = FaceEmbedding(
            embedding=q_emb,
            aligned_face=np.zeros((112, 112, 3), dtype=np.uint8),
            source_face=self.face,
        )
        frame_res = self.pipeline.process_frame(self.frame)
        self.assertEqual(len(frame_res.results), 1)
        self.assertEqual(frame_res.results[0].status, RecognitionStatus.UNKNOWN)

    def test_successful_search_with_candidates_is_recognized(self):
        emp_vec = _unit_vec(2)
        self.store.add_embedding("EMP01", "Nguyen Van A", emp_vec)

        hits = self.store.search(emp_vec)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].employee_id, "EMP01")

        self.pipeline.recognizer.extract_embedding.return_value = FaceEmbedding(
            embedding=emp_vec,
            aligned_face=np.zeros((112, 112, 3), dtype=np.uint8),
            source_face=self.face,
        )
        frame_res = self.pipeline.process_frame(self.frame)
        self.assertEqual(len(frame_res.results), 1)
        self.assertEqual(frame_res.results[0].status, RecognitionStatus.RECOGNIZED)
        self.assertEqual(frame_res.results[0].employee_id, "EMP01")

    def test_qdrant_timeout_maps_to_qdrant_unavailable(self):
        q_emb = _unit_vec(3)
        self.store._client.query_points = MagicMock(side_effect=TimeoutError("qdrant timed out"))

        with self.assertRaises(VectorStoreUnavailableError):
            self.store.search(q_emb)

        self.pipeline.recognizer.extract_embedding.return_value = FaceEmbedding(
            embedding=q_emb,
            aligned_face=np.zeros((112, 112, 3), dtype=np.uint8),
            source_face=self.face,
        )
        frame_res = self.pipeline.process_frame(self.frame)
        self.assertEqual(frame_res.results[0].status, RecognitionStatus.QDRANT_UNAVAILABLE)
        self.assertFalse(frame_res.results[0].is_recognized)
        self.assertIn("timed out", frame_res.results[0].error_message or "")

    def test_closed_client_maps_to_qdrant_unavailable(self):
        q_emb = _unit_vec(4)
        self.store._client = None
        self.store._initialized = True

        with self.assertRaises(VectorStoreUnavailableError):
            self.store.search(q_emb)

        self.pipeline.recognizer.extract_embedding.return_value = FaceEmbedding(
            embedding=q_emb,
            aligned_face=np.zeros((112, 112, 3), dtype=np.uint8),
            source_face=self.face,
        )
        frame_res = self.pipeline.process_frame(self.frame)
        self.assertEqual(frame_res.results[0].status, RecognitionStatus.QDRANT_UNAVAILABLE)

    def test_unexpected_search_exception_maps_to_qdrant_unavailable(self):
        q_emb = _unit_vec(5)
        self.store._client.query_points = MagicMock(side_effect=RuntimeError("corrupt storage"))

        with self.assertRaises(VectorStoreUnavailableError):
            self.store.search(q_emb)

        self.pipeline.recognizer.extract_embedding.return_value = FaceEmbedding(
            embedding=q_emb,
            aligned_face=np.zeros((112, 112, 3), dtype=np.uint8),
            source_face=self.face,
        )
        frame_res = self.pipeline.process_frame(self.frame)
        self.assertEqual(frame_res.results[0].status, RecognitionStatus.QDRANT_UNAVAILABLE)


class TestOnnxInitSafety(unittest.TestCase):
    def test_concurrent_initialization_passes_providers_without_patching_ort(self):
        import onnxruntime as ort

        orig_session = ort.InferenceSession
        calls = []

        class FakeFaceAnalysis:
            def __init__(self, **kwargs):
                calls.append(kwargs)
                self.models = {"recognition": MagicMock()}

            def prepare(self, **kwargs):
                pass

        with patch("insightface.app.FaceAnalysis", FakeFaceAnalysis):
            det = FaceDetector()
            rec = FaceRecognizer()

            errors = []

            def _init_det():
                try:
                    det.initialize()
                except Exception as exc:
                    errors.append(exc)

            def _init_rec():
                try:
                    rec.initialize()
                except Exception as exc:
                    errors.append(exc)

            threads = [
                threading.Thread(target=_init_det),
                threading.Thread(target=_init_rec),
                threading.Thread(target=_init_det),
                threading.Thread(target=_init_rec),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
                self.assertFalse(t.is_alive(), "ONNX initialization thread did not terminate before timeout")

        self.assertEqual(errors, [])
        self.assertIs(ort.InferenceSession, orig_session)
        self.assertEqual(len(calls), 2)
        for c in calls:
            self.assertEqual(c.get("providers"), config.PROVIDERS)

    def test_failed_initialization_leaves_ort_unchanged_and_uninitialized(self):
        import onnxruntime as ort

        orig_session = ort.InferenceSession

        class FailingFaceAnalysis:
            def __init__(self, **kwargs):
                raise RuntimeError("model load failed")

        with patch("insightface.app.FaceAnalysis", FailingFaceAnalysis):
            det = FaceDetector()
            with self.assertRaises(RuntimeError):
                det.initialize()
            self.assertFalse(det._initialized)
            self.assertIs(ort.InferenceSession, orig_session)


class TestQdrantLifecycle(unittest.TestCase):
    def test_admin_dashboard_closes_store_on_success_and_error(self):
        store_ok = MagicMock()
        store_ok.get_all_employees.return_value = [{"employee_id": "E1"}]
        with patch.object(admin_dashboard, "VectorStore", return_value=store_ok):
            cnt = admin_dashboard.get_registered_employee_count()
        self.assertEqual(cnt, 1)
        store_ok.close.assert_called_once()

        store_err = MagicMock()
        store_err.initialize.side_effect = RuntimeError("qdrant locked")
        with patch.object(admin_dashboard, "VectorStore", return_value=store_err):
            cnt_err = admin_dashboard.get_registered_employee_count()
        self.assertIsNone(cnt_err)
        store_err.close.assert_called_once()


class TestSqliteWalMode(unittest.TestCase):
    def test_wal_mode_enabled_and_concurrent_read_write(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_path = Path(tmp) / "wal_test.db"
            db = AttendanceDB(str(db_path))

            conn = sqlite3.connect(str(db_path), timeout=10.0)
            try:
                mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            finally:
                conn.close()
            self.assertEqual(str(mode).lower(), "wal")

            errors = []

            def _writer(idx: int):
                try:
                    res = db.check_in(f"EMP{idx:03d}", f"User {idx}")
                    if res["action"] != "check_in":
                        errors.append(f"unexpected action: {res}")
                except Exception as exc:
                    errors.append(repr(exc))

            def _reader():
                try:
                    for _ in range(5):
                        db.query_records(limit=50)
                        db.count_records()
                except Exception as exc:
                    errors.append(repr(exc))

            threads = [threading.Thread(target=_writer, args=(i,)) for i in range(6)]
            threads.extend(threading.Thread(target=_reader) for _ in range(3))
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
                self.assertFalse(t.is_alive(), "SQLite WAL worker thread did not terminate before timeout")

            self.assertEqual(errors, [])
            self.assertEqual(db.count_records(), 6)


if __name__ == "__main__":
    unittest.main()
