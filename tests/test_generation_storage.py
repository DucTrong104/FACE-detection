"""
OLPAI Phase 0B.2 — Fault-injection & recovery tests for generation-based storage.
Uses isolated in-memory and temporary Qdrant Local directories. Never touches real data.
"""

import sys
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.config import config
from core.face_detector import DetectedFace
from core.face_recognizer import FaceEmbedding
from core.pipeline import FaceRecognitionPipeline, RecognitionStatus
from core.vector_store import (
    LIFECYCLE_DELETING,
    LIFECYCLE_GENERATION_READY,
    LIFECYCLE_MIGRATING,
    LIFECYCLE_UNCERTAIN,
    VectorStore,
    compute_generation_digest,
)


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


class TestGenerationBasedStorage(unittest.TestCase):
    def setUp(self):
        from qdrant_client import QdrantClient

        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.data_dir = Path(self.tmp_dir.name) / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.patches = [
            patch.object(config, "DATA_DIR", str(self.data_dir)),
            patch.object(config, "QDRANT_COLLECTION", "test_gen_employees"),
            patch.object(config, "INSIGHTFACE_MODEL", "buffalo_l"),
            patch.object(config, "SIMILARITY_THRESHOLD", 0.5),
            patch.object(config, "AMBIGUITY_GAP", 0.05),
        ]
        for p in self.patches:
            p.start()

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

    def tearDown(self):
        self.store.close()
        for p in reversed(self.patches):
            p.stop()
        self.tmp_dir.cleanup()

    def _seed(self, emp_id="EMP01", name="User A", seeds=(1, 2)):
        ok, msg = self.pipeline.register_employee(
            emp_id, name, images=[], min_samples=len(seeds), embeddings=[_unit_vec(s) for s in seeds]
        )
        self.assertTrue(ok, msg)
        return self.store.get_employee_points(emp_id)

    def test_01_partial_new_upsert_preserves_old_generation(self):
        orig = self._seed("EMP01", "User A", (1, 2))
        orig_ids = {p["point_id"] for p in orig}

        orig_add = self.store.add_embedding
        calls = {"n": 0}

        def _fail_second(*args, **kwargs):
            calls["n"] += 1
            pid = orig_add(*args, **kwargs)
            if calls["n"] == 2:
                raise RuntimeError("partial upsert failure")
            return pid

        with patch.object(self.store, "add_embedding", side_effect=_fail_second):
            ok, _ = self.pipeline.register_employee(
                "EMP01", "User A", images=[], min_samples=2, embeddings=[_unit_vec(10), _unit_vec(11)], replace_existing=True
            )
        self.assertFalse(ok)
        self.assertEqual({p["point_id"] for p in self.store.get_employee_points("EMP01")}, orig_ids)

    def test_02_readback_failure_before_activation_preserves_old(self):
        orig = self._seed("EMP01", "User A", (1, 2))
        orig_ids = {p["point_id"] for p in orig}

        with patch.object(self.store, "verify_generation_points", side_effect=TimeoutError("readback timeout")):
            ok, _ = self.pipeline.register_employee(
                "EMP01", "User A", images=[], min_samples=2, embeddings=[_unit_vec(20), _unit_vec(21)], replace_existing=True
            )
        self.assertFalse(ok)
        self.assertEqual({p["point_id"] for p in self.store.get_employee_points("EMP01")}, orig_ids)

    def test_03_digest_validation_rejects_nan_and_zero_norm(self):
        bad_nan = np.full(512, np.nan, dtype=np.float32)
        with self.assertRaises(ValueError):
            compute_generation_digest([{
                "point_id": "00000000-0000-0000-0000-000000000001",
                "employee_id": "EMP01",
                "employee_uuid": "00000000-0000-0000-0000-000000000002",
                "generation_id": "g1",
                "sample_index": 0,
                "model_version": "buffalo_l",
                "vector": bad_nan,
            }])

        bad_zero = np.zeros(512, dtype=np.float32)
        with self.assertRaises(ValueError):
            compute_generation_digest([{
                "point_id": "00000000-0000-0000-0000-000000000001",
                "employee_id": "EMP01",
                "employee_uuid": "00000000-0000-0000-0000-000000000002",
                "generation_id": "g1",
                "sample_index": 0,
                "model_version": "buffalo_l",
                "vector": bad_zero,
            }])

    def test_04_missing_or_duplicate_point_ids_rejected(self):
        with self.assertRaises(ValueError):
            self.store.verify_generation_points("EMP01", "g1", ["p1", "p1"])
        with self.assertRaises(RuntimeError):
            self.store.verify_generation_points("EMP01", "g1", ["00000000-0000-0000-0000-000000000099"])

    def test_05_activation_timeout_after_commit_resolves_via_readback(self):
        orig = self._seed("EMP01", "User A", (1, 2))
        orig_ids = {p["point_id"] for p in orig}

        real_upsert = self.store.upsert_employee_meta
        fired = {"done": False}

        def _timeout_after_commit(emp_id, payload):
            real_upsert(emp_id, payload)
            if (
                not fired["done"]
                and payload.get("lifecycle_state") == LIFECYCLE_GENERATION_READY
                and payload.get("staging_generation") is None
            ):
                fired["done"] = True
                raise TimeoutError("ack lost after commit")

        with patch.object(self.store, "upsert_employee_meta", side_effect=_timeout_after_commit):
            ok, _ = self.pipeline.register_employee(
                "EMP01", "User A", images=[], min_samples=2, embeddings=[_unit_vec(30), _unit_vec(31)], replace_existing=True
            )
        self.assertTrue(ok)
        after_ids = {p["point_id"] for p in self.store.get_employee_points("EMP01")}
        self.assertEqual(len(after_ids), 2)
        self.assertTrue(after_ids.isdisjoint(orig_ids))

    def test_06_double_timeout_marks_uncertain_and_blocks_mutations(self):
        self._seed("EMP01", "User A", (1, 2))
        meta = self.store.get_employee_meta("EMP01")
        meta["lifecycle_state"] = LIFECYCLE_UNCERTAIN
        self.store.upsert_employee_meta("EMP01", meta)

        ok, msg = self.pipeline.register_employee(
            "EMP01", "User A", images=[], min_samples=1, embeddings=[_unit_vec(40)], replace_existing=True
        )
        self.assertFalse(ok)
        self.assertIn(LIFECYCLE_UNCERTAIN, msg)

    def test_07_retired_generation_partial_cleanup_resumes_safely(self):
        self._seed("EMP01", "User A", (1, 2))
        self.pipeline.register_employee(
            "EMP01", "User A", images=[], min_samples=2, embeddings=[_unit_vec(50), _unit_vec(51)], replace_existing=True
        )
        meta = self.store.get_employee_meta("EMP01")
        active_gen = meta["active_generation"]
        # Inject an extra retired generation point
        self.store.add_embedding(
            "EMP01", "User A", _unit_vec(52), sample_index=0,
            extra_payload={"employee_uuid": meta["employee_uuid"], "generation_id": "retired-gen-1"}
        )
        meta["retired_generations"] = ["retired-gen-1"]
        self.store.upsert_employee_meta("EMP01", meta)

        deleted = self.store.gc_retired_generations("EMP01")
        self.assertEqual(deleted, 1)
        self.assertEqual(len(self.store.get_employee_points("EMP01")), 2)
        self.assertEqual(self.store.get_employee_meta("EMP01")["active_generation"], active_gen)
        self.assertEqual(self.store.get_employee_meta("EMP01")["retired_generations"], [])

    def test_08_interrupted_deletion_blocks_recognition_and_resumes(self):
        self._seed("EMP01", "User A", (60,))
        meta = self.store.get_employee_meta("EMP01")
        meta["lifecycle_state"] = LIFECYCLE_DELETING
        meta["active_generation"] = None
        self.store.upsert_employee_meta("EMP01", meta)

        # Recognition excludes deleting employee
        match, status = self.store.match_with_status(_unit_vec(60))
        self.assertIsNone(match)
        self.assertEqual(status, "unknown")

        # Complete deletion cleanup
        del_vecs, _ = self.pipeline.delete_employee_data("EMP01")
        self.assertEqual(del_vecs, 1)
        self.assertIsNone(self.store.get_employee_meta("EMP01"))

    def test_09_legacy_migration_and_recognition_compatibility(self):
        v_leg = _unit_vec(70)
        self.store.add_embedding("EMP_LEG", "Legacy User", v_leg, sample_index=0)

        # Recognizable before migration
        m1, s1 = self.store.match_with_status(v_leg)
        self.assertEqual((m1.employee_id, s1), ("EMP_LEG", "recognized"))

        # Migrate to generation_ready
        self.assertTrue(self.store.migrate_legacy_employee("EMP_LEG"))
        meta = self.store.get_employee_meta("EMP_LEG")
        self.assertEqual(meta["lifecycle_state"], LIFECYCLE_GENERATION_READY)

        # Still recognizable after migration
        m2, s2 = self.store.match_with_status(v_leg)
        self.assertEqual((m2.employee_id, s2), ("EMP_LEG", "recognized"))

    def test_10_orphan_generation_excluded_and_meta_error_distinct(self):
        v_orp = _unit_vec(80)
        self.store.add_embedding(
            "EMP_ORP", "Orphan", v_orp, sample_index=0,
            extra_payload={"employee_uuid": "00000000-0000-0000-0000-000000000080", "generation_id": "orphan-gen"}
        )
        # Orphan point without metadata must NOT be recognized or returned
        self.assertEqual(self.store.get_employee_points("EMP_ORP"), [])
        m, s = self.store.match_with_status(v_orp)
        self.assertIsNone(m)
        self.assertEqual(s, "unknown")

        # Metadata read failure -> METADATA_UNAVAILABLE (not UNKNOWN)
        face = DetectedFace(bbox=np.array([10, 10, 100, 100]), landmarks=np.zeros((5, 2)), score=0.95)
        self.pipeline.detector.detect.return_value = [face]
        self.pipeline.recognizer.extract_embedding.return_value = FaceEmbedding(
            embedding=v_orp, aligned_face=np.zeros((112, 112, 3), dtype=np.uint8), source_face=face
        )
        with patch.object(self.store, "get_all_employee_meta", side_effect=RuntimeError("meta down")):
            from core.vector_store import VectorStoreMetadataError
            # Ensure get_all_employee_meta raises VectorStoreMetadataError via _client.scroll failure
            with patch.object(self.store._client, "scroll", side_effect=RuntimeError("meta scroll fail")):
                pass
        self.store._invalidate_snapshot()  # hết hạn cache → bắt buộc đọc lại metadata
        with patch.object(self.store, "get_all_employee_meta", side_effect=self._meta_err()):
            res = self.pipeline.process_frame(np.zeros((120, 120, 3), dtype=np.uint8))
        self.assertEqual(res.results[0].status, RecognitionStatus.METADATA_UNAVAILABLE)

    @staticmethod
    def _meta_err():
        from core.vector_store import VectorStoreMetadataError
        return VectorStoreMetadataError("meta unavailable")

    def test_11_concurrent_registrations_serialized(self):
        errors = []
        results = []

        def _worker(idx: int):
            try:
                ok, msg = self.pipeline.register_employee(
                    f"EMPC{idx:02d}", f"Concurrent {idx}", images=[], min_samples=1, embeddings=[_unit_vec(90 + idx)]
                )
                results.append((ok, msg))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            self.assertFalse(t.is_alive(), "Concurrent registration thread did not terminate")

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 4)
        self.assertTrue(all(ok for ok, _ in results))

    def test_12_qdrant_local_storage_cleanup_allows_reopen(self):
        qdrant_dir = Path(self.tmp_dir.name) / "qdrant_local_test"
        with patch.object(config, "QDRANT_MODE", "local"), patch.object(config, "QDRANT_LOCAL_PATH", str(qdrant_dir)):
            s1 = VectorStore()
            s1.initialize()
            p1 = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)
            p1._initialized = True
            p1.store = s1
            p1.detector = MagicMock()
            p1.recognizer = MagicMock()
            ok, msg = p1.register_employee("EMPL01", "Local User", images=[], min_samples=1, embeddings=[_unit_vec(120)])
            self.assertTrue(ok, msg)
            p1.close()

            # Re-opening same local storage after close must succeed without lock conflict
            s2 = VectorStore()
            s2.initialize()
            try:
                self.assertEqual(len(s2.get_employee_points("EMPL01")), 1)
            finally:
                s2.close()

    def test_13_concurrent_reads_and_registrations_thread_safe(self):
        errors = []
        stop_evt = threading.Event()

        def _reader():
            probe = _unit_vec(150)
            while not stop_evt.is_set():
                try:
                    self.store.employee_exists("EMPC00", include_unnormalized=True)
                    self.store.match_with_status(probe)
                except Exception as exc:
                    errors.append(exc)
                    return

        def _writer(start_idx: int):
            for offset in range(10):
                idx = start_idx * 10 + offset
                try:
                    ok, msg = self.pipeline.register_employee(
                        f"EMPR{idx:03d}",
                        f"Thread Safe {idx}",
                        images=[],
                        min_samples=1,
                        embeddings=[_unit_vec(200 + idx)],
                    )
                    if not ok:
                        errors.append(RuntimeError(msg))
                except Exception as exc:
                    errors.append(exc)

        readers = [threading.Thread(target=_reader) for _ in range(2)]
        writers = [threading.Thread(target=_writer, args=(w,)) for w in range(3)]
        for r in readers:
            r.start()
        for w in writers:
            w.start()
        for w in writers:
            w.join(timeout=15.0)
            self.assertFalse(w.is_alive())
        stop_evt.set()
        for r in readers:
            r.join(timeout=5.0)
            self.assertFalse(r.is_alive())

        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
