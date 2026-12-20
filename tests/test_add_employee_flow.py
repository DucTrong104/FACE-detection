"""
Unit tests cho luồng Thêm nhân viên từ Menu chính (start.py).

Chạy từ thư mục gốc dự án (FACE-detection):
    python -m pytest tests/test_add_employee_flow.py -v
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from start import (
    build_register_command,
    run_register_flow,
    validate_employee_input,
)


class TestAddEmployeeFlow(unittest.TestCase):
    def test_missing_id_or_name_rejected(self):
        ok1, msg1 = validate_employee_input("", "Nguyen Van A", set())
        self.assertFalse(ok1)
        self.assertIn("Mã nhân viên", msg1)

        ok2, msg2 = validate_employee_input("EMP01", "   ", set())
        self.assertFalse(ok2)
        self.assertIn("Họ và tên", msg2)

    def test_duplicate_employee_id_rejected(self):
        ok, msg = validate_employee_input("EMP01", "Nguyen Van A", {"EMP01", "EMP02"})
        self.assertFalse(ok)
        self.assertIn("đã tồn tại", msg)

    def test_valid_input_and_command_arguments(self):
        ok, msg = validate_employee_input("EMP03", "Lê Đức Trọng", {"EMP01"})
        self.assertTrue(ok)
        self.assertEqual(msg, "")

        cmd = build_register_command("D:\\OLPAI\\face_recognition_pipeline", "EMP03", "Lê Đức Trọng")
        self.assertIn("--mode", cmd)
        self.assertIn("camera", cmd)
        self.assertIn("--id", cmd)
        self.assertIn("EMP03", cmd)
        self.assertIn("--name", cmd)
        self.assertIn("Lê Đức Trọng", cmd)

    def test_registration_success_cancellation_and_error(self):
        runner_ok = MagicMock(return_value=SimpleNamespace(returncode=0))
        ok, msg_ok = run_register_flow(["python", "reg.py"], runner=runner_ok)
        self.assertTrue(ok)
        self.assertIn("hoàn tất", msg_ok)

        runner_cancel = MagicMock(return_value=SimpleNamespace(returncode=1))
        ok_c, msg_c = run_register_flow(["python", "reg.py"], runner=runner_cancel)
        self.assertFalse(ok_c)
        self.assertIn("hủy", msg_c)

        runner_err = MagicMock(side_effect=OSError("spawn failed"))
        ok_e, msg_e = run_register_flow(["python", "reg.py"], runner=runner_err)
        self.assertFalse(ok_e)
        self.assertIn("spawn failed", msg_e)

    def test_all_or_nothing_enrollment_fewer_than_n_valid_embeddings(self):
        from core.face_detector import DetectedFace
        from core.pipeline import FaceRecognitionPipeline

        for valid_count in (0, 1, 2, 4):
            pipeline = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)
            pipeline._initialized = True
            pipeline.MIN_FACE_SCORE = 0.5
            pipeline.store = MagicMock()
            pipeline.detector = MagicMock()
            pipeline.recognizer = MagicMock()

            face = DetectedFace(bbox=np.array([10, 10, 100, 100]), landmarks=np.zeros((5, 2)), score=0.9)
            # [FIX] pipeline giờ dùng detect() (yêu cầu đúng 1 mặt) thay vì detect_largest()
            pipeline.detector.detect.return_value = [face]
            # [ADD] MagicMock mặc định truthy → phải nói rõ "ID chưa tồn tại"
            pipeline.store.employee_exists.return_value = False
            fe_ok = SimpleNamespace(embedding=np.ones(512, dtype=np.float32))
            pipeline.recognizer.extract_embedding.side_effect = [fe_ok] * valid_count + [None] * (5 - valid_count)

            imgs = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(5)]
            ok, msg = pipeline.register_employee("EMP_NEW", "New User", imgs, min_samples=5)

            self.assertFalse(ok)
            self.assertIn("Hủy đăng ký", msg)
            pipeline.store.add_multiple_embeddings.assert_not_called()

    def test_partial_write_failure_rolls_back_only_current_points(self):
        from core.vector_store import VectorStore

        store = VectorStore.__new__(VectorStore)
        store._initialized = True
        store.delete_point = MagicMock()
        store.add_embedding = MagicMock(side_effect=["pt-1", "pt-2", RuntimeError("qdrant write failed")])

        embs = [np.ones(512, dtype=np.float32) for _ in range(3)]
        with self.assertRaises(RuntimeError):
            store.add_multiple_embeddings("EMP_NEW", "New User", embs)

        # Xóa pt-1, pt-2 và planned_pid của lần ghi thứ 3 (an toàn khi timeout sau ghi),
        # không chạm vào dữ liệu nhân viên khác
        deleted_ids = [call.args[0] for call in store.delete_point.call_args_list]
        self.assertEqual(deleted_ids[:2], ["pt-1", "pt-2"])
        self.assertEqual(len(deleted_ids), 3)

    def test_precomputed_embeddings_reused_without_reextraction(self):
        from core.pipeline import FaceRecognitionPipeline

        pipeline = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)
        pipeline._initialized = True
        pipeline.MIN_FACE_SCORE = 0.5
        pipeline.store = MagicMock()
        pipeline.store.add_multiple_embeddings.return_value = ["p1", "p2"]
        pipeline.store.employee_exists.return_value = False  # [ADD] xem giải thích ở trên
        pipeline.detector = MagicMock()
        pipeline.recognizer = MagicMock()

        embs = [np.ones(512, dtype=np.float32), np.ones(512, dtype=np.float32)]
        ok, _ = pipeline.register_employee("EMP_PRE", "Pre User", images=[], min_samples=2, embeddings=embs)

        self.assertTrue(ok)
        pipeline.detector.detect.assert_not_called()
        pipeline.recognizer.extract_embedding.assert_not_called()
        pipeline.store.add_multiple_embeddings.assert_called_once()


if __name__ == "__main__":
    unittest.main()
