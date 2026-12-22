"""
Comprehensive automated verification suite for OLPAI testing goal (T1–T6, T8.5, T9.1–T9.2, T10.4).

Uses strictly isolated temporary storage (Qdrant :memory:, temp Qdrant Local paths,
temp SQLite DBs, and temp image directories). Never touches real data or webcam.
"""

import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.attendance_db import COOLDOWN_SEC, TZ_VN, AttendanceDB
from core.config import config
from core.face_detector import DetectedFace
from core.pipeline import FaceRecognitionPipeline, RecognitionStatus
from core.validation import (
    normalize_employee_id,
    parse_batch_folder_name,
    validate_employee_id,
)
from core.vector_store import VectorStore, acquire_registration_lock
import scripts.register_employee as reg_cli
import start as start_app


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _blend_unit(v1: np.ndarray, v2: np.ndarray, target_cos: float) -> np.ndarray:
    ortho = v2 - float(np.dot(v1, v2)) * v1
    ortho = ortho / np.linalg.norm(ortho)
    out = target_cos * v1 + np.sqrt(max(0.0, 1.0 - target_cos ** 2)) * ortho
    return (out / np.linalg.norm(out)).astype(np.float32)


class FaultInjectingVectorStore(VectorStore):
    """
    Real in-memory VectorStore subclass that applies underlying mutations *before*
    injecting exceptions, timeouts, partial deletions, or rollback failures.
    """

    def __init__(self, client):
        super().__init__()
        self._client = client
        self._ensure_collection()
        self._initialized = True

        self.partial_delete_after: int | None = None
        self.raise_after_full_delete: Exception | None = None
        self.fail_next_get_employee_points: Exception | None = None
        self.fail_delete_point: Exception | None = None
        self.silent_leave_old_count: int | None = None
        self.add_embedding_fail_on_call: int | None = None
        self._add_call_count: int = 0
        self.applied_deletions: list[str] = []

    def add_embedding(self, employee_id, full_name, embedding, sample_index=0, extra_payload=None, point_id=None):
        self._add_call_count += 1
        pid = super().add_embedding(employee_id, full_name, embedding, sample_index, extra_payload, point_id=point_id)
        if self.add_embedding_fail_on_call is not None and self._add_call_count == self.add_embedding_fail_on_call:
            raise RuntimeError("injected timeout AFTER new embedding was persisted")
        return pid

    def delete_points(self, point_ids):
        ids = list(point_ids)
        if self.silent_leave_old_count is not None:
            to_delete = ids[: max(0, len(ids) - self.silent_leave_old_count)]
            if to_delete:
                super().delete_points(to_delete)
                self.applied_deletions.extend(to_delete)
            return

        if self.partial_delete_after is not None:
            subset = ids[: self.partial_delete_after]
            if subset:
                super().delete_points(subset)
                self.applied_deletions.extend(subset)
            raise RuntimeError(
                f"injected failure AFTER deleting {len(subset)}/{len(ids)} old points"
            )

        super().delete_points(ids)
        self.applied_deletions.extend(ids)
        if self.raise_after_full_delete is not None:
            exc = self.raise_after_full_delete
            self.raise_after_full_delete = None
            raise exc

    def delete_point(self, point_id):
        if self.fail_delete_point is not None:
            raise self.fail_delete_point
        super().delete_point(point_id)

    def get_employee_points(self, employee_id):
        if self.fail_next_get_employee_points is not None:
            exc = self.fail_next_get_employee_points
            self.fail_next_get_employee_points = None
            raise exc
        return super().get_employee_points(employee_id)


class TestComprehensiveT1ToT10(unittest.TestCase):
    def setUp(self):
        from qdrant_client import QdrantClient

        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.data_dir = Path(self.tmp_dir.name) / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.coll_name = "test_goal_employees"

        self.patches = [
            patch.object(config, "DATA_DIR", str(self.data_dir)),
            patch.object(config, "QDRANT_COLLECTION", self.coll_name),
            patch.object(config, "INSIGHTFACE_MODEL", "buffalo_l"),
            patch.object(config, "SIMILARITY_THRESHOLD", 0.5),
            patch.object(config, "AMBIGUITY_GAP", 0.05),
            patch.object(config, "ENROLL_MAX_SAMPLE_SIMILARITY", 0.92),
        ]
        for p in self.patches:
            p.start()

        self.client = QdrantClient(":memory:")
        self.store = FaultInjectingVectorStore(self.client)

        self.pipeline = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)
        self.pipeline._initialized = True
        self.pipeline.store = self.store
        self.pipeline.detector = MagicMock()
        self.pipeline.recognizer = MagicMock()

    def tearDown(self):
        self.store.close()
        for p in reversed(self.patches):
            p.stop()
        self.tmp_dir.cleanup()

    def _seed_employee(self, emp_id="EMP001", name="Nguyễn Văn A", seeds=(1, 2, 3)):
        embs = [_unit_vec(s) for s in seeds]
        ok, msg = self.pipeline.register_employee(
            emp_id, name, images=[], min_samples=len(embs), embeddings=embs
        )
        self.assertTrue(ok, msg)
        pts = self.store.get_employee_points(emp_id)
        return pts

    # ------------------------------------------------------------------
    # T1. Employee Replacement and Deletion
    # ------------------------------------------------------------------

    def test_t1_1_successful_replacement_state_and_uuid(self):
        orig = self._seed_employee("EMP001", "Nguyễn Văn A", (1, 2, 3))
        orig_ids = {p["point_id"] for p in orig}
        orig_uuid = orig[0]["employee_uuid"]
        other = self._seed_employee("EMP002", "Trần Thị B", (10, 11))
        other_ids = {p["point_id"] for p in other}

        ok, _ = self.pipeline.register_employee(
            "EMP001", "Nguyễn Văn A", images=[], min_samples=2,
            embeddings=[_unit_vec(21), _unit_vec(22)], replace_existing=True,
        )
        self.assertTrue(ok)
        after = self.store.get_employee_points("EMP001")
        self.assertEqual(len(after), 2)
        self.assertTrue({p["point_id"] for p in after}.isdisjoint(orig_ids))
        self.assertEqual({p["employee_uuid"] for p in after}, {orig_uuid})
        self.assertEqual({p["employee_id"] for p in after}, {"EMP001"})
        self.assertEqual({p["full_name"] for p in after}, {"Nguyễn Văn A"})
        # Unrelated employee unchanged
        self.assertEqual({p["point_id"] for p in self.store.get_employee_points("EMP002")}, other_ids)

    def test_t1_2_insufficient_valid_samples_preserves_old(self):
        orig = self._seed_employee("EMP001", "User A", (1, 2, 3))
        orig_ids = {p["point_id"] for p in orig}

        ok, _ = self.pipeline.register_employee(
            "EMP001", "User A", images=[], min_samples=3,
            embeddings=[_unit_vec(50), None], replace_existing=True,
        )
        self.assertFalse(ok)
        after = self.store.get_employee_points("EMP001")
        self.assertEqual({p["point_id"] for p in after}, orig_ids)

    def test_t1_3_write_failure_after_partial_new_persist_cleans_up(self):
        orig = self._seed_employee("EMP001", "User A", (1, 2))
        orig_ids = {p["point_id"] for p in orig}

        # Fail on 2nd new embedding AFTER it has actually been written to Qdrant
        self.store._add_call_count = 0
        self.store.add_embedding_fail_on_call = 2
        ok, _ = self.pipeline.register_employee(
            "EMP001", "User A", images=[], min_samples=3,
            embeddings=[_unit_vec(31), _unit_vec(32), _unit_vec(33)], replace_existing=True,
        )
        self.assertFalse(ok)
        after = self.store.get_employee_points("EMP001")
        self.assertEqual({p["point_id"] for p in after}, orig_ids)

    def test_t1_4_partial_delete_old_followed_by_exception_preserves_valid_generation(self):
        """
        Mutating fault injection: delete 1 of 3 old points, then raise.
        Required invariant: final state MUST be either complete old (3) OR complete new (2),
        never an incomplete old generation (2 of 3) or 0 vectors.
        """
        orig = self._seed_employee("EMP001", "User A", (1, 2, 3))
        orig_ids = {p["point_id"] for p in orig}

        self.store.partial_delete_after = 1
        ok, msg = self.pipeline.register_employee(
            "EMP001", "User A", images=[], min_samples=2,
            embeddings=[_unit_vec(41), _unit_vec(42)], replace_existing=True,
        )
        self.assertFalse(ok)
        self.assertEqual(len(self.store.applied_deletions), 1)

        after = self.store.get_employee_points("EMP001")
        after_ids = {p["point_id"] for p in after}
        complete_old = after_ids == orig_ids
        complete_new = (len(after_ids) == 2 and after_ids.isdisjoint(orig_ids))
        self.assertTrue(
            complete_old or complete_new,
            f"T1.4 FAILED (expected defect in non-generation store): "
            f"left {len(after_ids)} points ({after_ids & orig_ids} old remaining); msg={msg}",
        )

    def test_t1_5_readback_failure_after_successful_delete_must_not_leave_zero_vectors(self):
        """
        Mutating fault injection: old points are completely deleted, THEN post-delete
        read-back raises TimeoutError. System must NOT blindly delete valid new vectors.
        """
        orig = self._seed_employee("EMP001", "User A", (1, 2, 3))
        orig_ids = {p["point_id"] for p in orig}

        real_get = self.store.get_employee_points
        calls = {"n": 0}

        def _get_side_effect(emp_id):
            calls["n"] += 1
            # 1st call reads existing_points before write; 2nd call is post-delete verification
            if calls["n"] == 2:
                raise TimeoutError("timeout reading back after old delete succeeded")
            return real_get(emp_id)

        with patch.object(self.store, "get_employee_points", side_effect=_get_side_effect):
            ok, msg = self.pipeline.register_employee(
                "EMP001", "User A", images=[], min_samples=2,
                embeddings=[_unit_vec(61), _unit_vec(62)], replace_existing=True,
            )

        after = real_get("EMP001")
        after_ids = {p["point_id"] for p in after}
        self.assertEqual(len(self.store.applied_deletions), 3)
        self.assertTrue(
            len(after_ids) > 0,
            f"T1.5 FAILED (expected defect in non-generation store): "
            f"employee left with 0 vectors after read-back timeout! ok={ok}, msg={msg}",
        )

    def test_t1_6_rollback_failure_must_not_claim_cancelled(self):
        orig = self._seed_employee("EMP001", "User A", (1, 2))
        orig_ids = {p["point_id"] for p in orig}

        self.store.raise_after_full_delete = RuntimeError("delete ack lost")
        self.store.fail_delete_point = RuntimeError("qdrant unavailable during rollback")

        ok, msg = self.pipeline.register_employee(
            "EMP001", "User A", images=[], min_samples=2,
            embeddings=[_unit_vec(71), _unit_vec(72)], replace_existing=True,
        )
        self.assertFalse(ok)
        self.assertNotIn(
            "Đã hủy đăng ký",
            msg,
            f"T1.6 FAILED: misleadingly reported cancelled when rollback failed! msg={msg}",
        )

    def test_t1_7_silent_leftover_old_vectors_rejected(self):
        orig = self._seed_employee("EMP001", "User A", (1, 2, 3))
        orig_ids = {p["point_id"] for p in orig}
        orig_meta = self.store.get_employee_meta("EMP001")
        orig_gen = orig_meta["active_generation"]

        self.store.silent_leave_old_count = 1
        new_v1, new_v2 = _unit_vec(81), _unit_vec(82)
        ok, msg = self.pipeline.register_employee(
            "EMP001", "User A", images=[], min_samples=2,
            embeddings=[new_v1, new_v2], replace_existing=True,
        )
        self.assertFalse(ok)
        self.assertIn("chưa hoàn tất", msg)

        meta = self.store.get_employee_meta("EMP001")
        self.assertIsNotNone(meta)
        self.assertEqual(meta["lifecycle_state"], "generation_ready")
        new_gen = meta["active_generation"]
        self.assertNotEqual(new_gen, orig_gen)
        self.assertIn(orig_gen, meta["retired_generations"])

        after = self.store.get_employee_points("EMP001")
        after_ids = {p["point_id"] for p in after}
        self.assertEqual(len(after_ids), 2)
        self.assertTrue(
            after_ids.isdisjoint(orig_ids),
            f"T1.7 FAILED: active generation overlapped with G_old! msg={msg}",
        )
        self.assertTrue(all(p.get("generation_id") == new_gen for p in after))

        # Recognition excludes G_old and recognizes G_new
        self.assertEqual(self.store.match_with_status(_unit_vec(1)), (None, "unknown"))
        res_new, status_new = self.store.match_with_status(new_v1)
        self.assertEqual(status_new, "recognized")
        self.assertEqual(res_new.employee_id, "EMP001")
        self.assertEqual(res_new.payload.get("generation_id"), new_gen)

        # Restore normal deletion and verify idempotent GC cleanup
        self.store.silent_leave_old_count = 0
        self.assertEqual(self.store.gc_retired_generations(employee_id="EMP001"), 1)
        meta_after_gc = self.store.get_employee_meta("EMP001")
        self.assertEqual(meta_after_gc["retired_generations"], [])
        self.assertEqual(self.store.gc_retired_generations(employee_id="EMP001"), 0)
        self.assertEqual(
            {p["point_id"] for p in self.store.get_employee_points("EMP001")},
            after_ids,
        )

    def test_t1_8_employee_deletion_removes_vectors_and_images_keeps_attendance_and_others(self):
        self._seed_employee("EMP001", "User 1", (1, 2))
        self._seed_employee("EMP002", "User 2", (3, 4))
        img = np.zeros((16, 16, 3), dtype=np.uint8)
        reg_cli.persist_enrolled_images("EMP001", [img], data_dir=str(self.data_dir))
        reg_cli.persist_enrolled_images("EMP002", [img], data_dir=str(self.data_dir))
        extra_file = self.data_dir / "keep_me.txt"
        extra_file.write_text("keep", encoding="utf-8")

        db = AttendanceDB(str(self.data_dir / "attendance.db"))
        self.assertEqual(db.check_in("EMP001", "User 1")["action"], "check_in")

        del_vecs, del_imgs = self.pipeline.delete_employee_data("EMP001", data_dir=str(self.data_dir))
        self.assertEqual(del_vecs, 2)
        self.assertTrue(del_imgs)
        self.assertEqual(len(self.store.get_employee_points("EMP001")), 0)
        self.assertFalse((self.data_dir / "employees" / "EMP001").exists())
        self.assertEqual(len(self.store.get_employee_points("EMP002")), 2)
        self.assertTrue((self.data_dir / "employees" / "EMP002").exists())
        self.assertTrue(extra_file.exists())
        self.assertEqual(len(db.get_by_employee("EMP001")), 1)

    def test_t1_9_delete_nonexistent_employee(self):
        self._seed_employee("EMP002", "User 2", (3,))
        del_vecs, del_imgs = self.pipeline.delete_employee_data("NOPE999", data_dir=str(self.data_dir))
        self.assertEqual((del_vecs, del_imgs), (0, False))
        self.assertEqual(len(self.store.get_employee_points("EMP002")), 1)

    # ------------------------------------------------------------------
    # T2. Employee UUID & Metadata Consistency
    # ------------------------------------------------------------------

    def test_t2_1_to_t2_4_uuid_lifecycle(self):
        pts = self._seed_employee("EMP010", "Lifecycle User", (1, 2, 3))
        uuids = {p["employee_uuid"] for p in pts}
        self.assertEqual(len(uuids), 1)
        u1 = next(iter(uuids))

        # T2.2 allow_existing keeps UUID
        ok_add, _ = self.pipeline.register_employee(
            "EMP010", "Lifecycle User", images=[], min_samples=1,
            embeddings=[_unit_vec(4)], allow_existing=True,
        )
        self.assertTrue(ok_add)
        self.assertEqual({p["employee_uuid"] for p in self.store.get_employee_points("EMP010")}, {u1})

        # T2.3 replace_existing keeps UUID
        ok_rep, _ = self.pipeline.register_employee(
            "EMP010", "Lifecycle User", images=[], min_samples=2,
            embeddings=[_unit_vec(5), _unit_vec(6)], replace_existing=True,
        )
        self.assertTrue(ok_rep)
        self.assertEqual({p["employee_uuid"] for p in self.store.get_employee_points("EMP010")}, {u1})

        # T2.4 delete then re-register same ID generates NEW UUID
        self.pipeline.delete_employee_data("EMP010", data_dir=str(self.data_dir))
        pts_new = self._seed_employee("EMP010", "New Person", (7, 8))
        u2 = pts_new[0]["employee_uuid"]
        self.assertNotEqual(u1, u2)

    def test_t2_5_inconsistent_uuids_must_be_rejected(self):
        self.store.add_embedding("EMP_BAD", "User X", _unit_vec(1), 0, {"employee_uuid": "uuid-1"})
        self.store.add_embedding("EMP_BAD", "User X", _unit_vec(2), 1, {"employee_uuid": "uuid-2"})

        ok, msg = self.pipeline.register_employee(
            "EMP_BAD", "User X", images=[], min_samples=1,
            embeddings=[_unit_vec(3)], allow_existing=True,
        )
        self.assertFalse(ok, f"T2.5 FAILED: allowed allow_existing with conflicting UUIDs! msg={msg}")

    def test_t2_6_legacy_points_without_uuid_must_not_mix_uuids(self):
        # Insert raw legacy points with NO employee_uuid
        self.store.add_embedding("EMP_LEG", "Legacy User", _unit_vec(1), 0)
        self.store.add_embedding("EMP_LEG", "Legacy User", _unit_vec(2), 1)
        ok, msg = self.pipeline.register_employee(
            "EMP_LEG", "Legacy User", images=[], min_samples=1,
            embeddings=[_unit_vec(3)], allow_existing=True,
        )
        if ok:
            uuids = {p.get("employee_uuid") for p in self.store.get_employee_points("EMP_LEG")}
            self.assertEqual(len(uuids), 1, f"T2.6 FAILED: mixed missing and new UUIDs: {uuids}")
            self.assertNotIn(None, uuids)

    def test_t2_7_allow_existing_conflicting_name_must_be_rejected(self):
        self._seed_employee("EMP_NM", "Original Name", (1,))
        ok, msg = self.pipeline.register_employee(
            "EMP_NM", "Conflicting Name", images=[], min_samples=1,
            embeddings=[_unit_vec(2)], allow_existing=True,
        )
        self.assertFalse(ok, f"T2.7 FAILED: allowed conflicting full_name on allow_existing! msg={msg}")

    # ------------------------------------------------------------------
    # T3. Employee ID Validation & Duplicate Prevention
    # ------------------------------------------------------------------

    def test_t3_1_case_normalization_duplicate_blocked(self):
        self._seed_employee("emp001", "Lower Case", (1,))
        ok, _ = self.pipeline.register_employee(
            "EMP001", "Upper Case", images=[], min_samples=1, embeddings=[_unit_vec(2)]
        )
        self.assertFalse(ok)
        self.assertEqual(len(self.store.get_employee_points("EMP001")), 1)

    def test_t3_2_legacy_unnormalized_lowercase_id_duplicate_check(self):
        from qdrant_client.models import PointStruct
        # Bypass VectorStore normalization to simulate legacy lowercase point in Qdrant
        self.client.upsert(
            collection_name=self.coll_name,
            points=[
                PointStruct(
                    id="11111111-1111-4111-8111-111111111111",
                    vector=_unit_vec(1).tolist(),
                    payload={
                        "employee_id": "emp_leg",
                        "full_name": "Legacy Lower",
                        "sample_index": 0,
                        "model_version": "buffalo_l",
                    },
                )
            ],
        )
        ok, msg = self.pipeline.register_employee(
            "EMP_LEG", "New Upper", images=[], min_samples=1, embeddings=[_unit_vec(2)]
        )
        self.assertFalse(
            ok,
            f"T3.2 FAILED: duplicate created because legacy lowercase 'emp_leg' was invisible to normalized lookup! msg={msg}",
        )

    def test_t3_3_invalid_ids_rejected_across_all_entry_points(self):
        bad_ids = ["../x", "CON", "EMP 001", "EMP__01", "A" * 33]
        for bad in bad_ids:
            # Core validation
            self.assertFalse(validate_employee_id(bad)[0], f"validate_employee_id accepted {bad}")
            # GUI validation helper (start.py)
            self.assertFalse(start_app.validate_employee_input(bad, "Valid Name", set())[0], f"GUI accepted {bad}")
            # Core registration API
            ok_api, _ = self.pipeline.register_employee(bad, "Valid Name", images=[], min_samples=1, embeddings=[_unit_vec(1)])
            self.assertFalse(ok_api, f"pipeline accepted {bad}")
            # Batch parser
            self.assertFalse(parse_batch_folder_name(f"{bad}__Valid_Name")[0], f"batch accepted {bad}")
            # CLI validator
            args = SimpleNamespace(list=False, delete=False, mode="camera", id=bad, name="Valid Name", samples=5, folder=None, root=None)
            self.assertFalse(reg_cli.validate_cli_args(args)[0], f"CLI accepted {bad}")

    def test_t3_4_and_t3_5_batch_parsing(self):
        ok, eid, name, _ = parse_batch_folder_name("EMP_001__Nguyen_Van_A")
        self.assertTrue(ok)
        self.assertEqual(eid, "EMP_001")
        self.assertEqual(name, "Nguyen Van A")

        ok_bad, _, _, _ = parse_batch_folder_name("EMP_001_Nguyen")
        self.assertFalse(ok_bad)

    # ------------------------------------------------------------------
    # T4. Locking and Concurrency
    # ------------------------------------------------------------------

    def test_t4_3_nested_lock_no_deadlock_and_depth_resets(self):
        from core.vector_store import _HELD_FILE_LOCK_DEPTH

        lock_dir = str(self.data_dir / "nest_lock")
        with acquire_registration_lock(lock_dir=lock_dir, timeout_sec=2.0):
            with acquire_registration_lock(lock_dir=lock_dir, timeout_sec=2.0):
                self.assertEqual(sum(_HELD_FILE_LOCK_DEPTH.values()), 2)
        self.assertEqual(len(_HELD_FILE_LOCK_DEPTH), 0)

    def test_t4_4_exception_inside_lock_releases_everything(self):
        from core.vector_store import _HELD_FILE_LOCK_DEPTH

        lock_dir = str(self.data_dir / "exc_lock")
        with self.assertRaises(RuntimeError):
            with acquire_registration_lock(lock_dir=lock_dir, timeout_sec=2.0):
                raise RuntimeError("boom")
        self.assertEqual(len(_HELD_FILE_LOCK_DEPTH), 0)
        # Re-acquire must succeed immediately
        with acquire_registration_lock(lock_dir=lock_dir, timeout_sec=2.0):
            pass

    def test_t4_5_terminated_process_releases_os_file_lock(self):
        lock_dir = Path(self.tmp_dir.name) / "kill_lock"
        lock_dir.mkdir(parents=True, exist_ok=True)
        holder_code = (
            f"import sys, time; sys.path.insert(0, {str(BASE_DIR)!r}); "
            "from core.vector_store import acquire_registration_lock; "
            f"ctx = acquire_registration_lock(lock_dir={str(lock_dir)!r}, timeout_sec=5.0); "
            "ctx.__enter__(); print('LOCKED', flush=True); time.sleep(30)"
        )
        proc = subprocess.Popen(
            [sys.executable, "-B", "-c", holder_code],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            line = proc.stdout.readline().strip()
            self.assertEqual(line, "LOCKED")
            proc.terminate()
            proc.wait(timeout=5)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            proc.stdout.close()
            proc.stderr.close()

        # After OS reaps terminated process, lock must be acquirable
        with acquire_registration_lock(lock_dir=str(lock_dir), timeout_sec=3.0):
            acquired = True
        self.assertTrue(acquired)

    def test_t4_6_lock_timeout_across_processes(self):
        lock_dir = Path(self.tmp_dir.name) / "to_lock"
        lock_dir.mkdir(parents=True, exist_ok=True)
        holder_code = (
            f"import sys, time; sys.path.insert(0, {str(BASE_DIR)!r}); "
            "from core.vector_store import acquire_registration_lock; "
            f"ctx = acquire_registration_lock(lock_dir={str(lock_dir)!r}, timeout_sec=5.0); "
            "ctx.__enter__(); print('LOCKED', flush=True); time.sleep(10)"
        )
        proc = subprocess.Popen(
            [sys.executable, "-B", "-c", holder_code],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            self.assertEqual(proc.stdout.readline().strip(), "LOCKED")
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                with acquire_registration_lock(lock_dir=str(lock_dir), timeout_sec=0.4, poll_interval_sec=0.05):
                    pass
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 3.0)
        finally:
            proc.terminate()
            proc.wait(timeout=5)
            proc.stdout.close()
            proc.stderr.close()

    def test_t4_8_concurrent_normal_and_replace_consistent(self):
        self._seed_employee("EMP_MIX", "Original", (1, 2))
        barrier = threading.Barrier(2)
        results = {}

        def _normal():
            barrier.wait()
            results["normal"] = self.pipeline.register_employee(
                "EMP_MIX", "Normal", images=[], min_samples=2,
                embeddings=[_unit_vec(10), _unit_vec(11)], replace_existing=False,
            )[0]

        def _replace():
            barrier.wait()
            results["replace"] = self.pipeline.register_employee(
                "EMP_MIX", "Replaced", images=[], min_samples=2,
                embeddings=[_unit_vec(20), _unit_vec(21)], replace_existing=True,
            )[0]

        t1 = threading.Thread(target=_normal)
        t2 = threading.Thread(target=_replace)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        self.assertEqual(results["normal"], False)
        self.assertEqual(results["replace"], True)
        pts = self.store.get_employee_points("EMP_MIX")
        self.assertEqual(len(pts), 2)
        self.assertEqual({p["full_name"] for p in pts}, {"Replaced"})

    # ------------------------------------------------------------------
    # T5. Recognition & Enrollment Thresholds
    # ------------------------------------------------------------------

    def test_t5_1_to_t5_3_and_t5_6_recognition_and_config_thresholds(self):
        v_a = _unit_vec(100)
        v_b = _unit_vec(200)
        self.store.add_embedding("A", "Alice", v_a, 0)
        self.store.add_embedding("B", "Bob", v_b, 0)

        m, status = self.store.match_with_status(v_a)
        self.assertEqual((m.employee_id, status), ("A", "recognized"))

        m_unk, status_unk = self.store.match_with_status(_unit_vec(300))
        self.assertEqual((m_unk, status_unk), (None, "unknown"))

        # Ambiguous when gap < AMBIGUITY_GAP
        mid = (v_a + v_b) / np.linalg.norm(v_a + v_b)
        with patch.object(config, "SIMILARITY_THRESHOLD", 0.3):
            m_amb, status_amb = self.store.match_with_status(mid)
            self.assertEqual((m_amb, status_amb), (None, "ambiguous"))

        # T5.6 threshold driven by config (blend with an independent 3rd vector so gap >= AMBIGUITY_GAP)
        near_a = _blend_unit(v_a, _unit_vec(400), 0.72)
        with patch.object(config, "SIMILARITY_THRESHOLD", 0.80):
            self.assertEqual(self.store.match_with_status(near_a)[1], "unknown")
        with patch.object(config, "SIMILARITY_THRESHOLD", 0.65):
            self.assertEqual(self.store.match_with_status(near_a)[1], "recognized")

    def test_t5_4_and_t5_5_enrollment_similarity_and_low_quality(self):
        v0 = _unit_vec(55)
        too_close = _blend_unit(v0, _unit_vec(56), 0.95)
        ok_div, _ = reg_cli.check_sample_diversity(too_close, [v0])
        self.assertFalse(ok_div)

        # Config-driven diversity threshold
        with patch.object(config, "ENROLL_MAX_SAMPLE_SIMILARITY", 0.99):
            self.assertTrue(reg_cli.check_sample_diversity(too_close, [v0])[0])

        # Low-quality face rejected during recognition & enrollment
        low_face = DetectedFace(bbox=np.array([10, 10, 100, 100]), landmarks=np.zeros((5, 2)), score=0.4)
        self.pipeline.detector.detect.return_value = [low_face]
        ok_low, _ = self.pipeline.register_employee("EMP_LQ", "Low Q", [np.zeros((100, 100, 3), np.uint8)], min_samples=1)
        self.assertFalse(ok_low)
        rec_low = self.pipeline._process_single_face(np.zeros((100, 100, 3), np.uint8), low_face)
        self.assertEqual(rec_low.status, RecognitionStatus.LOW_QUALITY)

    # ------------------------------------------------------------------
    # T6. Attendance Session Integrity (midnight + previous-day open)
    # ------------------------------------------------------------------

    def test_t6_5_previous_day_open_session_auto_closed(self):
        db_path = str(self.data_dir / "att_prev.db")
        db = AttendanceDB(db_path)
        conn = sqlite3.connect(db_path)
        conn.execute(
            "INSERT INTO attendance (employee_id, full_name, check_in, check_out, date) "
            "VALUES ('EMP01', 'User A', '08:00:00', 'unknown', '2026-12-15')"
        )
        conn.commit()
        conn.close()

        t_next = datetime(2026, 12, 17, 8, 30, 0, tzinfo=TZ_VN)
        with patch("core.attendance_db._now_utc", return_value=t_next.astimezone()):
            res = db.check_in("EMP01", "User A")
        self.assertEqual(res["action"], "check_in")

        rows = db.query_records(search="EMP01")
        by_date = {r["date"]: r for r in rows}
        self.assertEqual(by_date["2026-12-15"]["check_out_vn"], "23:59:59")
        self.assertEqual(by_date["2026-12-15"]["work_seconds"], 0)
        self.assertIn("Tự động đóng", by_date["2026-12-15"]["note"])
        self.assertEqual(by_date["2026-12-17"]["check_in_vn"], "08:30:00")
        self.assertIsNone(by_date["2026-12-17"]["check_out_vn"])

    def test_t6_7_timezone_gmt7_date_boundary(self):
        db = AttendanceDB(str(self.data_dir / "att_tz.db"))
        # 2026-12-19 18:00 UTC == 2026-12-20 01:00 GMT+7
        t_utc = datetime(2026, 12, 19, 18, 0, 0, tzinfo=timezone_utc())
        with patch("core.attendance_db._now_utc", return_value=t_utc):
            r_in = db.check_in("EMP_TZ", "TZ User")
        self.assertEqual(r_in["date"], "2026-12-20")
        self.assertEqual(r_in["check_in_vn"], "01:00:00")

        t_out = t_utc + timedelta(hours=2, minutes=15)
        with patch("core.attendance_db._now_utc", return_value=t_out):
            r_out = db.check_out("EMP_TZ", "TZ User")
        self.assertEqual(r_out["check_out_vn"], "03:15:00")
        self.assertEqual(r_out["work_seconds"], 2 * 3600 + 15 * 60)

    # ------------------------------------------------------------------
    # T9.1 Biometric Privacy: default SAVE_ENROLLMENT_IMAGES=false
    # ------------------------------------------------------------------

    def test_t9_1_no_raw_images_created_when_disabled(self):
        self.assertFalse(config.SAVE_ENROLLMENT_IMAGES)
        self._seed_employee("EMP_PRIV", "Private User", (1, 2))
        emp_root = self.data_dir / "employees"
        created_imgs = list(emp_root.rglob("*.jpg")) if emp_root.exists() else []
        self.assertEqual(created_imgs, [])


def timezone_utc():
    from datetime import timezone
    return timezone.utc


if __name__ == "__main__":
    unittest.main()
