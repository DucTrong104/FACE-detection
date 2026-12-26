"""
Regression tests cho toàn bộ 11 hạng mục kiểm toán đăng ký nhân viên (Employee Registration Audit).
"""

import os
import sqlite3
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.attendance_db import AttendanceDB
from core.config import config
from core.face_detector import DetectedFace
from core.font_utils import put_text_box_vi
from core.pipeline import FaceRecognitionPipeline, delete_employee_images
from core.validation import (
    normalize_employee_id,
    parse_batch_folder_name,
    validate_employee_id,
    validate_full_name,
    validate_sample_count,
)
from core.vector_store import VectorStore
import scripts.register_employee as reg_cli


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _blend_unit(v1: np.ndarray, v2: np.ndarray, target_cos: float) -> np.ndarray:
    """Tạo vector đơn vị có cosine similarity xấp xỉ `target_cos` với `v1`."""
    ortho = v2 - float(np.dot(v1, v2)) * v1
    ortho = ortho / np.linalg.norm(ortho)
    out = target_cos * v1 + np.sqrt(max(0.0, 1.0 - target_cos ** 2)) * ortho
    return (out / np.linalg.norm(out)).astype(np.float32)


class TestRegistrationAuditFixes(unittest.TestCase):
    def setUp(self):
        from qdrant_client import QdrantClient

        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.data_dir = Path(self.tmp_dir.name) / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.coll_name = "test_reg_audit"
        self.patches = [
            patch.object(config, "DATA_DIR", str(self.data_dir)),
            patch.object(config, "QDRANT_COLLECTION", self.coll_name),
            patch.object(config, "INSIGHTFACE_MODEL", "buffalo_l"),
        ]
        for p in self.patches:
            p.start()

        self.client = QdrantClient(":memory:")
        self.store = VectorStore()
        self.store._client = self.client
        self.store._ensure_collection()
        self.store._initialized = True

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

    # ------------------------------------------------------------------
    # 1. Critical: [3] Delete & Re-register preserves data on failure/cancel
    # ------------------------------------------------------------------
    def test_replace_existing_preserves_old_data_when_new_registration_fails(self):
        old_v1, old_v2 = _unit_vec(1), _unit_vec(2)
        ok, _ = self.pipeline.register_employee(
            "EMP001", "Nguyễn Văn Cũ", images=[], min_samples=2, embeddings=[old_v1, old_v2]
        )
        self.assertTrue(ok)
        orig_ids = {p["point_id"] for p in self.store.get_employee_points("EMP001")}
        self.assertEqual(len(orig_ids), 2)

        # Lần đăng ký lại bị thiếu mẫu (chỉ 1/3 mẫu hợp lệ) -> dữ liệu cũ phải còn nguyên
        ok_fail, _ = self.pipeline.register_employee(
            "EMP001",
            "Nguyễn Văn Mới",
            images=[],
            min_samples=3,
            embeddings=[_unit_vec(3)],
            replace_existing=True,
        )
        self.assertFalse(ok_fail)
        after_fail = self.store.get_employee_points("EMP001")
        self.assertEqual({p["point_id"] for p in after_fail}, orig_ids)
        self.assertEqual(after_fail[0]["full_name"], "Nguyễn Văn Cũ")

        # Lần đăng ký lại đủ 2 mẫu hợp lệ -> thay thế nguyên tử sang dữ liệu mới
        new_v1, new_v2 = _unit_vec(10), _unit_vec(11)
        ok_rep, _ = self.pipeline.register_employee(
            "EMP001",
            "Nguyễn Văn Mới",
            images=[],
            min_samples=2,
            embeddings=[new_v1, new_v2],
            replace_existing=True,
        )
        self.assertTrue(ok_rep)
        replaced = self.store.get_employee_points("EMP001")
        self.assertEqual(len(replaced), 2)
        self.assertTrue({p["point_id"] for p in replaced}.isdisjoint(orig_ids))
        self.assertEqual(replaced[0]["full_name"], "Nguyễn Văn Mới")

    def test_cli_choice_3_requires_confirmation_and_does_not_predelete(self):
        self.pipeline.register_employee(
            "EMP001", "Nguyễn Văn A", images=[], min_samples=1, embeddings=[_unit_vec(1)]
        )
        folder = Path(self.tmp_dir.name) / "imgs"
        folder.mkdir()

        with patch.object(reg_cli, "FaceRecognitionPipeline", return_value=self.pipeline), \
             patch("builtins.input", side_effect=["3", "no"]):
            with self.assertRaises(SystemExit) as ctx:
                reg_cli.main(["--mode", "folder", "--id", "EMP001", "--name", "A", "--folder", str(folder)])
            self.assertEqual(ctx.exception.code, 0)

        # Dữ liệu cũ vẫn còn nguyên khi người dùng từ chối xác nhận
        self.assertEqual(len(self.store.get_employee_points("EMP001")), 1)

    # ------------------------------------------------------------------
    # 2. Critical: Add Samples continues numbering & no overwrite
    # ------------------------------------------------------------------
    def test_persist_enrolled_images_continues_numbering_and_replaces_safely(self):
        img1 = np.full((32, 32, 3), 50, dtype=np.uint8)
        img2 = np.full((32, 32, 3), 180, dtype=np.uint8)

        first_batch = reg_cli.persist_enrolled_images(
            "emp001", [img1, img1], data_dir=str(self.data_dir), replace_existing=False
        )
        self.assertEqual([p.name for p in first_batch], ["sample_01.jpg", "sample_02.jpg"])

        # Add samples tiếp theo phải bắt đầu từ sample_03.jpg, không ghi đè sample_01.jpg
        second_batch = reg_cli.persist_enrolled_images(
            "EMP001", [img2], data_dir=str(self.data_dir), replace_existing=False
        )
        self.assertEqual([p.name for p in second_batch], ["sample_03.jpg"])
        emp_dir = self.data_dir / "employees" / "EMP001"
        self.assertEqual(
            sorted(p.name for p in emp_dir.glob("sample_*.jpg")),
            ["sample_01.jpg", "sample_02.jpg", "sample_03.jpg"],
        )

        # Replace existing thay bằng bộ mẫu mới từ sample_01.jpg sau khi ghi file tạm thành công
        replaced_batch = reg_cli.persist_enrolled_images(
            "EMP001", [img2], data_dir=str(self.data_dir), replace_existing=True
        )
        self.assertEqual([p.name for p in replaced_batch], ["sample_01.jpg"])
        self.assertEqual(sorted(p.name for p in emp_dir.glob("sample_*.jpg")), ["sample_01.jpg"])

    # ------------------------------------------------------------------
    # 3. Critical: CLI validation & normalization before pipeline init
    # ------------------------------------------------------------------
    def test_cli_validates_id_name_and_positive_samples_before_pipeline_init(self):
        with patch.object(reg_cli, "FaceRecognitionPipeline") as mock_pipe_cls:
            for bad_argv in [
                ["--mode", "camera", "--id", "EMP001", "--name", "Nguyen A", "--samples", "0"],
                ["--mode", "camera", "--id", "EMP001", "--name", "Nguyen A", "--samples", "-3"],
                ["--mode", "camera", "--id", "EMP 001", "--name", "Nguyen A", "--samples", "5"],
                ["--mode", "camera", "--id", "CON", "--name", "Nguyen A", "--samples", "5"],
                ["--delete", "--id", "../evil"],
            ]:
                with self.assertRaises(SystemExit) as ctx:
                    reg_cli.main(bad_argv)
                self.assertEqual(ctx.exception.code, 1)
            mock_pipe_cls.assert_not_called()

        # Normalization emp001 == EMP001 trong kiểm tra trùng lặp
        self.pipeline.register_employee(
            "emp001", "User Lower", images=[], min_samples=1, embeddings=[_unit_vec(1)]
        )
        self.assertTrue(self.store.employee_exists("EMP001"))
        self.assertTrue(self.store.employee_exists("emp001"))
        ok_dup, _ = self.pipeline.register_employee(
            "EMP001", "User Upper", images=[], min_samples=1, embeddings=[_unit_vec(2)]
        )
        self.assertFalse(ok_dup)

    # ------------------------------------------------------------------
    # 4. Important: Batch folder parsing & validation
    # ------------------------------------------------------------------
    def test_batch_folder_parser_handles_underscores_in_id_and_vietnamese_names(self):
        ok, emp_id, name, err = parse_batch_folder_name("emp_001__Nguyễn_Văn_Ánh")
        self.assertTrue(ok, err)
        self.assertEqual(emp_id, "EMP_001")
        self.assertEqual(name, "Nguyễn Văn Ánh")

        # Từ chối thư mục chỉ có 1 dấu '_' gây nhập nhằng giữa ID và tên
        ok_amb, _, _, _ = parse_batch_folder_name("EMP_001_Nguyen")
        self.assertFalse(ok_amb)

        # Từ chối tên quá dài hoặc ID thiết bị Windows
        ok_res, _, _, _ = parse_batch_folder_name("NUL__Nguyen_Van_A")
        self.assertFalse(ok_res)
        ok_long, _, _, _ = parse_batch_folder_name("EMP01__" + "A" * 105)
        self.assertFalse(ok_long)

    # ------------------------------------------------------------------
    # 5. Important: Pose guidance & inter-sample similarity / pose diversity
    # ------------------------------------------------------------------
    def test_pose_guidance_and_sample_diversity_rejection(self):
        guides = [reg_cli.get_pose_guidance(i) for i in range(5)]
        self.assertEqual(len(set(guides)), 5)

        v_base = _unit_vec(42)
        v_near_dup = _blend_unit(v_base, _unit_vec(43), 0.96)
        v_diverse = _blend_unit(v_base, _unit_vec(44), 0.78)

        lm_front = np.array([[40, 50], [80, 50], [60, 70], [45, 92], [75, 92]], dtype=np.float32)
        lm_left = np.array([[40, 50], [80, 50], [48, 70], [45, 92], [75, 92]], dtype=np.float32)
        pose_front = reg_cli.estimate_face_pose(lm_front)
        pose_left = reg_cli.estimate_face_pose(lm_left)
        self.assertIsNotNone(pose_front)
        self.assertIsNotNone(pose_left)

        # Mẫu quá giống (similarity >= 0.92) bị từ chối kèm gợi ý khi góc mặt chưa đổi
        ok_dup, msg_dup = reg_cli.check_sample_diversity(
            v_near_dup, [v_base], new_pose=pose_front, existing_poses=[pose_front]
        )
        self.assertFalse(ok_dup)
        self.assertIn("quá giống", msg_dup)
        self.assertIn("góc mặt chưa thay đổi", msg_dup)

        # Landmark 5 điểm chỉ dùng để hướng dẫn, KHÔNG loại cứng mẫu khi similarity < ngưỡng (0.88 < 0.92)
        v_same_pose = _blend_unit(v_base, _unit_vec(45), 0.88)
        ok_pose, _ = reg_cli.check_sample_diversity(
            v_same_pose, [v_base], new_pose=pose_front, existing_poses=[pose_front]
        )
        self.assertTrue(ok_pose)

        # Mẫu đổi góc mặt hợp lệ (sim = 0.78) được chấp nhận
        ok_div, _ = reg_cli.check_sample_diversity(
            v_diverse, [v_base], new_pose=pose_left, existing_poses=[pose_front]
        )
        self.assertTrue(ok_div)

    # ------------------------------------------------------------------
    # 6. Important: Atomic duplicate check under concurrent registration
    # ------------------------------------------------------------------
    def test_concurrent_registration_prevents_duplicate_records(self):
        barrier = threading.Barrier(2)
        outcomes = []

        def _worker(seed: int):
            barrier.wait()
            ok, _ = self.pipeline.register_employee(
                "EMP_RACE",
                "Race User",
                images=[],
                min_samples=2,
                embeddings=[_unit_vec(seed), _unit_vec(seed + 100)],
            )
            outcomes.append(ok)

        t1 = threading.Thread(target=_worker, args=(1,))
        t2 = threading.Thread(target=_worker, args=(2,))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        self.assertEqual(sorted(outcomes), [False, True])
        self.assertEqual(len(self.store.get_employee_points("EMP_RACE")), 2)

    # ------------------------------------------------------------------
    # 7. Important: Default save_images=False & delete removes raw images only
    # ------------------------------------------------------------------
    def test_default_save_images_false_and_safe_biometric_deletion_preserves_attendance(self):
        self.assertFalse(config.SAVE_ENROLLMENT_IMAGES)

        # Tạo dữ liệu cho EMP001 và EMP002 (Qdrant + thư mục ảnh thô + lịch sử SQLite)
        self.pipeline.register_employee(
            "EMP001", "User 1", images=[], min_samples=1, embeddings=[_unit_vec(1)]
        )
        self.pipeline.register_employee(
            "EMP002", "User 2", images=[], min_samples=1, embeddings=[_unit_vec(2)]
        )
        img = np.zeros((20, 20, 3), dtype=np.uint8)
        reg_cli.persist_enrolled_images("EMP001", [img], data_dir=str(self.data_dir))
        reg_cli.persist_enrolled_images("EMP002", [img], data_dir=str(self.data_dir))

        db = AttendanceDB(str(self.data_dir / "attendance.db"))
        self.assertEqual(db.check_in("EMP001", "User 1")["action"], "check_in")

        deleted_vecs, deleted_imgs = self.pipeline.delete_employee_data(
            "emp001", data_dir=str(self.data_dir)
        )
        self.assertEqual(deleted_vecs, 1)
        self.assertTrue(deleted_imgs)
        self.assertFalse((self.data_dir / "employees" / "EMP001").exists())

        # EMP002 không bị ảnh hưởng, và lịch sử chấm công của EMP001 vẫn còn nguyên
        self.assertTrue((self.data_dir / "employees" / "EMP002").exists())
        self.assertEqual(len(self.store.get_employee_points("EMP002")), 1)
        self.assertEqual(len(db.get_by_employee("EMP001")), 1)

    # ------------------------------------------------------------------
    # 8. Minor: Hardcoded regex ignores env override & blocks Windows device names
    # ------------------------------------------------------------------
    def test_hardcoded_regex_ignores_env_override_and_blocks_reserved_names(self):
        with patch.dict(os.environ, {"EMPLOYEE_ID_PATTERN": ".*"}):
            self.assertFalse(validate_employee_id("../evil")[0])
            self.assertFalse(validate_employee_id("EMP 001")[0])

        for reserved in ("CON", "con", "PRN", "AUX", "NUL", "COM1", "com9", "LPT1", "lpt9", "EMP__01"):
            self.assertFalse(validate_employee_id(reserved)[0], reserved)

        with self.assertRaises(ValueError):
            delete_employee_images("../employees", data_dir=str(self.data_dir))

    # ------------------------------------------------------------------
    # 9 & 10. Minor: Vietnamese Pillow rendering & unified score threshold
    # ------------------------------------------------------------------
    def test_vietnamese_overlay_rendering_and_unified_threshold(self):
        self.assertEqual(FaceRecognitionPipeline.MIN_FACE_SCORE, config.ENROLL_MIN_FACE_SCORE)
        frame = np.zeros((120, 420, 3), dtype=np.uint8)
        rendered = put_text_box_vi(frame.copy(), "Nhân viên: Nguyễn Văn Ánh (EMP001)", (10, 10), size=20)
        self.assertEqual(rendered.shape, frame.shape)
        self.assertGreater(int(np.sum(rendered)), 0)

    # ------------------------------------------------------------------
    # 11. Minor: Mutually exclusive CLI flags (exit 2) & no [FIX]/[ADD] comments
    # ------------------------------------------------------------------
    def test_mutually_exclusive_cli_flags_and_clean_comments(self):
        for conflict in [
            ["--list", "--delete", "--id", "EMP001"],
            ["--list", "--mode", "camera"],
            ["--delete", "--id", "EMP001", "--mode", "folder"],
        ]:
            with self.assertRaises(SystemExit) as ctx:
                reg_cli.parse_args(conflict)
            self.assertEqual(ctx.exception.code, 2)

        prod_dirs = [
            BASE_DIR / "start.py",
            *sorted((BASE_DIR / "core").glob("*.py")),
            *sorted((BASE_DIR / "scripts").glob("*.py")),
            *sorted((BASE_DIR / "evaluation").glob("*.py")),
        ]
        for py_file in prod_dirs:
            text = py_file.read_text(encoding="utf-8")
            self.assertNotIn("[FIX]", text, f"Còn tag [FIX] trong {py_file.name}")
            self.assertNotIn("[ADD]", text, f"Còn tag [ADD] trong {py_file.name}")

    # ------------------------------------------------------------------
    # 12. Fault-injection tests for replace_existing & post-replace check
    # ------------------------------------------------------------------
    def test_replace_existing_fault_injection_on_write_delete_and_postcheck(self):
        old_v1, old_v2 = _unit_vec(71), _unit_vec(72)
        ok, _ = self.pipeline.register_employee(
            "EMP_REP", "Old User", images=[], min_samples=2, embeddings=[old_v1, old_v2]
        )
        self.assertTrue(ok)
        orig_pts = self.store.get_employee_points("EMP_REP")
        orig_ids = {p["point_id"] for p in orig_pts}
        orig_uuid = orig_pts[0]["employee_uuid"]
        self.assertEqual(len(orig_ids), 2)

        # Case A: Lỗi ở bước ghi mới (add_multiple_embeddings) -> vector cũ còn nguyên 100%
        real_add = self.store.add_embedding
        call_n = {"n": 0}

        def _fail_second_add(*args, **kwargs):
            call_n["n"] += 1
            if call_n["n"] == 2:
                raise RuntimeError("simulated write failure on 2nd vector")
            return real_add(*args, **kwargs)

        with patch.object(self.store, "add_embedding", side_effect=_fail_second_add):
            ok_w, _ = self.pipeline.register_employee(
                "EMP_REP",
                "New User",
                images=[],
                min_samples=2,
                embeddings=[_unit_vec(82), _unit_vec(83)],
                replace_existing=True,
            )
        self.assertFalse(ok_w)
        self.assertEqual({p["point_id"] for p in self.store.get_employee_points("EMP_REP")}, orig_ids)

        # Case B: Kích hoạt thế hệ mới thành công nhưng xóa thế hệ cũ ném ngoại lệ ->
        # giữ nguyên G_new active, G_old nằm trong retired_generations để GC dọn lại an toàn
        orig_gen = self.store.get_employee_meta("EMP_REP")["active_generation"]
        new_b1, new_b2 = _unit_vec(84), _unit_vec(85)
        with patch.object(self.store, "delete_points", side_effect=RuntimeError("delete old failed")):
            ok_d, msg_d = self.pipeline.register_employee(
                "EMP_REP",
                "New User",
                images=[],
                min_samples=2,
                embeddings=[new_b1, new_b2],
                replace_existing=True,
            )
        self.assertFalse(ok_d)
        self.assertIn("chưa hoàn tất", msg_d)
        meta_b = self.store.get_employee_meta("EMP_REP")
        self.assertEqual(meta_b["lifecycle_state"], "generation_ready")
        gen_b = meta_b["active_generation"]
        self.assertNotEqual(gen_b, orig_gen)
        self.assertIn(orig_gen, meta_b["retired_generations"])
        active_b = self.store.get_employee_points("EMP_REP")
        active_b_ids = {p["point_id"] for p in active_b}
        self.assertEqual(len(active_b_ids), 2)
        self.assertTrue(active_b_ids.isdisjoint(orig_ids))
        self.assertTrue(all(p.get("generation_id") == gen_b for p in active_b))
        self.assertEqual(self.store.match_with_status(old_v1), (None, "unknown"))
        res_b, st_b = self.store.match_with_status(new_b1)
        self.assertEqual(st_b, "recognized")
        self.assertEqual(res_b.employee_id, "EMP_REP")
        self.assertEqual(res_b.payload.get("generation_id"), gen_b)
        self.assertEqual(self.store.gc_retired_generations(employee_id="EMP_REP"), 2)
        self.assertEqual(self.store.get_employee_meta("EMP_REP")["retired_generations"], [])
        self.assertEqual(self.store.gc_retired_generations(employee_id="EMP_REP"), 0)
        self.assertEqual({p["point_id"] for p in self.store.get_employee_points("EMP_REP")}, active_b_ids)

        # Case C: delete_points âm thầm không xóa -> G_new vẫn active, G_old ở retired_generations và GC dọn sạch khi chạy lại
        new_c1, new_c2 = _unit_vec(86), _unit_vec(87)
        with patch.object(self.store, "delete_points", return_value=None):
            ok_post, msg_post = self.pipeline.register_employee(
                "EMP_REP",
                "New User",
                images=[],
                min_samples=2,
                embeddings=[new_c1, new_c2],
                replace_existing=True,
            )
        self.assertFalse(ok_post)
        self.assertIn("chưa hoàn tất", msg_post)
        meta_c = self.store.get_employee_meta("EMP_REP")
        self.assertEqual(meta_c["lifecycle_state"], "generation_ready")
        gen_c = meta_c["active_generation"]
        self.assertNotEqual(gen_c, gen_b)
        self.assertIn(gen_b, meta_c["retired_generations"])
        active_c = self.store.get_employee_points("EMP_REP")
        active_c_ids = {p["point_id"] for p in active_c}
        self.assertEqual(len(active_c_ids), 2)
        self.assertTrue(active_c_ids.isdisjoint(active_b_ids))
        self.assertTrue(all(p.get("generation_id") == gen_c for p in active_c))
        self.assertEqual(self.store.match_with_status(new_b1), (None, "unknown"))
        res_c, st_c = self.store.match_with_status(new_c1)
        self.assertEqual(st_c, "recognized")
        self.assertEqual(res_c.employee_id, "EMP_REP")
        self.assertEqual(res_c.payload.get("generation_id"), gen_c)
        self.assertEqual(self.store.gc_retired_generations(employee_id="EMP_REP"), 2)
        self.assertEqual(self.store.get_employee_meta("EMP_REP")["retired_generations"], [])
        self.assertEqual(self.store.gc_retired_generations(employee_id="EMP_REP"), 0)
        self.assertEqual({p["point_id"] for p in self.store.get_employee_points("EMP_REP")}, active_c_ids)

        # Case D: Thay thế thành công -> đúng 2 vector mới và giữ nguyên employee_uuid nội bộ
        ok_ok, _ = self.pipeline.register_employee(
            "EMP_REP",
            "New User",
            images=[],
            min_samples=2,
            embeddings=[_unit_vec(88), _unit_vec(89)],
            replace_existing=True,
        )
        self.assertTrue(ok_ok)
        final_pts = self.store.get_employee_points("EMP_REP")
        self.assertEqual(len(final_pts), 2)
        self.assertTrue({p["point_id"] for p in final_pts}.isdisjoint(orig_ids))
        self.assertTrue(all(p["employee_uuid"] == orig_uuid for p in final_pts))

    # ------------------------------------------------------------------
    # 13. Real 2-subprocess test on QDRANT_MODE=local & font fallback
    # ------------------------------------------------------------------
    def test_two_subprocesses_against_real_qdrant_local_storage(self):
        import subprocess

        qdrant_dir = Path(self.tmp_dir.name) / "qdrant_local_mp"
        data_dir = Path(self.tmp_dir.name) / "data_mp"
        data_dir.mkdir(parents=True, exist_ok=True)

        worker_code = (
            "import os, sys, numpy as np\n"
            f"sys.path.insert(0, {str(BASE_DIR)!r})\n"
            f"os.environ['QDRANT_MODE'] = 'local'\n"
            f"os.environ['QDRANT_LOCAL_PATH'] = {str(qdrant_dir)!r}\n"
            f"os.environ['DATA_DIR'] = {str(data_dir)!r}\n"
            "from core.pipeline import FaceRecognitionPipeline\n"
            "from core.vector_store import acquire_registration_lock\n"
            "seed = int(sys.argv[1])\n"
            "v = np.random.default_rng(seed).normal(size=512).astype(np.float32)\n"
            "v = v / np.linalg.norm(v)\n"
            "try:\n"
            "    with acquire_registration_lock(timeout_sec=15.0):\n"
            "        p = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)\n"
            "        from core.vector_store import VectorStore\n"
            "        p.store = VectorStore()\n"
            "        p.store.initialize()\n"
            "        p._initialized = True\n"
            "        try:\n"
            "            ok, msg = p.register_employee('EMP_MP', f'User {seed}', [], min_samples=1, embeddings=[v])\n"
            "            print('RESULT:' + ('OK' if ok else 'DUP'))\n"
            "        finally:\n"
            "            p.store.close()\n"
            "except Exception as e:\n"
            "    print('RESULT:LOCKED:' + type(e).__name__)\n"
        )

        p1 = subprocess.Popen(
            [sys.executable, "-B", "-c", worker_code, "101"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        p2 = subprocess.Popen(
            [sys.executable, "-B", "-c", worker_code, "202"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        out1, err1 = p1.communicate(timeout=30)
        out2, err2 = p2.communicate(timeout=30)

        tags = []
        for out in (out1, out2):
            for line in out.splitlines():
                if line.startswith("RESULT:"):
                    tags.append(line.split("RESULT:", 1)[1].strip())

        # Đúng 1 tiến trình ghi thành công ('OK'), tiến trình còn lại bị chặn trùng ('DUP')
        self.assertEqual(sorted(tags), ["DUP", "OK"], f"out1={out1}\nerr1={err1}\nout2={out2}\nerr2={err2}")

        # Kiểm tra dữ liệu thực trên đĩa chỉ có đúng 1 vector cho EMP_MP
        from qdrant_client import QdrantClient
        verify_client = QdrantClient(path=str(qdrant_dir))
        try:
            cnt = verify_client.count("employees").count
            self.assertEqual(cnt, 1)
        finally:
            verify_client.close()

        # Kịch bản 2: Một tiến trình đang giữ QdrantClient(path=...) (như khi đang mở camera CLI),
        # tiến trình thứ hai khởi tạo VectorStore().initialize() ở QDRANT_MODE=local ->
        # Qdrant tự từ chối bằng RuntimeError mà không đụng độ hay gây treo với acquire_registration_lock
        holder = VectorStore()
        with patch.object(config, "QDRANT_MODE", "local"), \
             patch.object(config, "QDRANT_LOCAL_PATH", str(qdrant_dir)), \
             patch.object(config, "QDRANT_COLLECTION", "employees"):
            holder.initialize()
            try:
                contender_code = (
                    "import os, sys\n"
                    f"sys.path.insert(0, {str(BASE_DIR)!r})\n"
                    f"os.environ['QDRANT_MODE'] = 'local'\n"
                    f"os.environ['QDRANT_LOCAL_PATH'] = {str(qdrant_dir)!r}\n"
                    f"os.environ['DATA_DIR'] = {str(data_dir)!r}\n"
                    "from core.vector_store import VectorStore\n"
                    "s = VectorStore()\n"
                    "try:\n"
                    "    s.initialize()\n"
                    "    print('CONTENDER:UNEXPECTED_OK')\n"
                    "except RuntimeError as e:\n"
                    "    print('CONTENDER:QDRANT_LOCKED')\n"
                    "finally:\n"
                    "    s.close()\n"
                )
                proc_c = subprocess.run(
                    [sys.executable, "-B", "-c", contender_code],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertIn("CONTENDER:QDRANT_LOCKED", proc_c.stdout, proc_c.stderr)
            finally:
                holder.close()

    def test_pillow_missing_ttf_fallback_does_not_crash(self):
        import core.font_utils as fu

        saved_cache = dict(fu._font_cache)
        saved_flag = fu._unicode_ttf_available
        try:
            fu._font_cache.clear()
            fu._unicode_ttf_available = None
            with patch.object(fu, "_FONT_CANDIDATES", ["Z:/nonexistent_font_12345.ttf"]):
                frame = np.zeros((100, 400, 3), dtype=np.uint8)
                out = fu.put_text_box_vi(frame.copy(), "Đặng Nguyễn Đức Trọng", (10, 20), size=20)
                self.assertEqual(out.shape, frame.shape)
                self.assertGreater(int(np.sum(out)), 0)
        finally:
            fu._font_cache.clear()
            fu._font_cache.update(saved_cache)
            fu._unicode_ttf_available = saved_flag

    def test_duplicate_face_across_different_employee_ids_is_rejected(self):
        v1 = _unit_vec(201)
        v1_near = _blend_unit(v1, _unit_vec(202), 0.85)
        v2 = _unit_vec(203)

        ok1, msg1 = self.pipeline.register_employee(
            "EMP_A", "Nguyễn Văn A", images=[], min_samples=1, embeddings=[v1]
        )
        self.assertTrue(ok1, msg1)

        # Cố đăng ký cùng khuôn mặt (hoặc gần giống >= threshold) cho mã EMP_B -> phải bị chặn
        ok2, msg2 = self.pipeline.register_employee(
            "EMP_B", "Trần Văn B", images=[], min_samples=1, embeddings=[v1_near]
        )
        self.assertFalse(ok2)
        self.assertIn("EMP_A", msg2)
        self.assertEqual(self.store.get_employee_points("EMP_B"), [])

        # Chính EMP_A được phép replace_existing bằng chính khuôn mặt của mình
        ok_self, msg_self = self.pipeline.register_employee(
            "EMP_A", "Nguyễn Văn A", images=[], min_samples=1, embeddings=[v1_near], replace_existing=True
        )
        self.assertTrue(ok_self, msg_self)

        # Đăng ký người khác (EMP_B với vector khác v2) thành công;
        # nhưng không cho replace EMP_A bằng khuôn mặt của EMP_B
        ok_b, _ = self.pipeline.register_employee(
            "EMP_B", "Trần Văn B", images=[], min_samples=1, embeddings=[v2]
        )
        self.assertTrue(ok_b)
        ok_hijack, msg_hijack = self.pipeline.register_employee(
            "EMP_A", "Nguyễn Văn A", images=[], min_samples=1, embeddings=[v2], replace_existing=True
        )
        self.assertFalse(ok_hijack)
        self.assertIn("EMP_B", msg_hijack)

        # Sau khi xóa EMP_A thì khuôn mặt v1_near có thể đăng ký lại dưới mã mới EMP_C
        self.pipeline.delete_employee_data("EMP_A", data_dir=str(self.data_dir))
        ok_c, msg_c = self.pipeline.register_employee(
            "EMP_C", "Lê Văn C", images=[], min_samples=1, embeddings=[v1_near]
        )
        self.assertTrue(ok_c, msg_c)


if __name__ == "__main__":
    unittest.main()
