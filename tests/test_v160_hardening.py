"""
[ADD] Test cho các bản sửa v1.6.0 (theo đánh giá BTL):
  1. Evaluator dùng .embedding (không còn AttributeError .vector)
  2. _ensure_collection KHÔNG tự xóa dữ liệu; kiểm tra size/distance/model_version
  3. Đăng ký: từ chối ảnh 0 mặt / nhiều mặt, ID rỗng / sai định dạng / trùng
  4. add_embedding kiểm tra số chiều, NaN; scroll phân trang; match_with_status 1 query
  5. Chọn ngưỡng trên validation (select_threshold)

Chạy: python -m pytest tests -v
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

try:
    import qdrant_client  # noqa: F401
    HAS_QDRANT = True
except ImportError:  # pragma: no cover
    HAS_QDRANT = False


def _unit(seed: int, dim: int = 512) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _face(score: float = 0.9):
    from core.face_detector import DetectedFace
    return DetectedFace(bbox=np.array([10, 10, 110, 110]), landmarks=np.zeros((5, 2)), score=score)


# ----------------------------------------------------------------------
# 1. Evaluator
# ----------------------------------------------------------------------
class TestEvaluatorEmbeddingAttr(unittest.TestCase):
    def test_extract_uses_embedding_attribute(self):
        from evaluation.evaluate_recognition import extract_dataset_embeddings

        detector = MagicMock()
        detector.detect.return_value = [_face()]
        recognizer = MagicMock()
        # spec=["embedding", ...] → truy cập .vector sẽ ném AttributeError như đối tượng thật
        fe = MagicMock(spec=["embedding", "aligned_face", "source_face"])
        fe.embedding = _unit(1)
        recognizer.extract_embedding.return_value = fe

        with patch("evaluation.evaluate_recognition.FaceDetector.preprocess_image", return_value=np.zeros((50, 50, 3), np.uint8)):
            embs, stats = extract_dataset_embeddings({"p1": [Path("a.jpg"), Path("b.jpg")]}, detector, recognizer)

        self.assertEqual(stats["valid_embeddings"], 2)
        self.assertTrue(np.allclose(embs[0][2], fe.embedding))


# ----------------------------------------------------------------------
# 2 + 4. VectorStore với Qdrant in-memory thật
# ----------------------------------------------------------------------
@unittest.skipUnless(HAS_QDRANT, "cần qdrant-client")
class TestVectorStoreSafety(unittest.TestCase):
    COLL = "test_employees"

    def setUp(self):
        from qdrant_client import QdrantClient
        from core.config import config
        from core.vector_store import VectorStore

        self.config = config
        self.patches = [
            patch.object(config, "QDRANT_COLLECTION", self.COLL),
            patch.object(config, "INSIGHTFACE_MODEL", "buffalo_l"),
            patch.object(config, "SIMILARITY_THRESHOLD", 0.5),
            patch.object(config, "AMBIGUITY_GAP", 0.05),
            patch.object(config, "TOP_K", 5),
        ]
        for p in self.patches:
            p.start()
        self.client = QdrantClient(":memory:")
        self.store = VectorStore()
        self.store._client = self.client

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def _create(self, size=512, distance="COSINE"):
        from qdrant_client.models import Distance, VectorParams
        self.client.create_collection(
            self.COLL, vectors_config=VectorParams(size=size, distance=getattr(Distance, distance))
        )

    def test_creates_collection_when_missing(self):
        self.store._ensure_collection()
        info = self.client.get_collection(self.COLL)
        self.assertEqual(info.config.params.vectors.size, 512)

    def test_wrong_size_raises_and_keeps_data(self):
        from qdrant_client.models import PointStruct
        from core.vector_store import CollectionConfigError

        self._create(size=128)
        self.client.upsert(self.COLL, [PointStruct(id=1, vector=[0.1] * 128, payload={"employee_id": "OLD"})])

        with self.assertRaises(CollectionConfigError):
            self.store._ensure_collection()
        # Dữ liệu cũ phải còn nguyên — bản cũ sẽ xóa sạch ở đây
        self.assertEqual(self.client.count(self.COLL).count, 1)

    def test_wrong_distance_raises(self):
        from core.vector_store import CollectionConfigError
        self._create(distance="EUCLID")
        with self.assertRaises(CollectionConfigError):
            self.store._ensure_collection()

    def test_read_error_is_not_swallowed_into_delete(self):
        self._create()
        self.client.delete_collection = MagicMock()
        with patch.object(self.client, "get_collection", side_effect=ConnectionError("blip")):
            with self.assertRaises(ConnectionError):
                self.store._ensure_collection()
        self.client.delete_collection.assert_not_called()

    def test_model_version_mismatch_raises(self):
        from core.vector_store import CollectionConfigError
        self.store._ensure_collection()
        self.store._initialized = True
        self.store.add_embedding("EMP1", "A", _unit(1))
        with patch.object(self.config, "INSIGHTFACE_MODEL", "buffalo_s"):
            with self.assertRaises(CollectionConfigError):
                self.store._ensure_collection()

    def test_add_embedding_validates_vector(self):
        self.store._ensure_collection()
        self.store._initialized = True
        with self.assertRaises(ValueError):
            self.store.add_embedding("EMP1", "A", np.ones(128, np.float32))
        bad = _unit(2).copy()
        bad[0] = np.nan
        with self.assertRaises(ValueError):
            self.store.add_embedding("EMP1", "A", bad)
        with self.assertRaises(ValueError):
            self.store.add_embedding("EMP1", "A", np.zeros(512, np.float32))
        self.assertEqual(self.store.count(), 0)

    def test_pagination_and_exists(self):
        self.store._ensure_collection()
        self.store._initialized = True
        self.store.SCROLL_PAGE = 3  # ép phân trang với ít dữ liệu
        for i in range(4):
            self.store.add_multiple_embeddings(f"E{i}", f"N{i}", [_unit(10 * i + k) for k in range(2)])
        emps = self.store.get_all_employees()
        self.assertEqual(len(emps), 4)
        self.assertTrue(all(e["sample_count"] == 2 for e in emps))
        self.assertTrue(self.store.employee_exists("E2"))
        self.assertFalse(self.store.employee_exists("NOPE"))

    def test_match_with_status(self):
        self.store._ensure_collection()
        self.store._initialized = True
        a, b = _unit(100), _unit(200)
        self.store.add_embedding("A", "Alice", a)
        self.store.add_embedding("B", "Bob", b)

        best, status = self.store.match_with_status(a)
        self.assertEqual((best.employee_id, status), ("A", "recognized"))

        best, status = self.store.match_with_status(_unit(300))  # người lạ
        self.assertEqual((best, status), (None, "unknown"))

        # Vector nằm giữa A và B → similarity gần bằng nhau → ambiguous
        mid = (a + b) / np.linalg.norm(a + b)
        with patch.object(self.config, "SIMILARITY_THRESHOLD", 0.3):
            best, status = self.store.match_with_status(mid)
        self.assertEqual((best, status), (None, "ambiguous"))


# ----------------------------------------------------------------------
# 3. Đăng ký nhân viên
# ----------------------------------------------------------------------
class TestRegistrationValidation(unittest.TestCase):
    def _pipeline(self, exists=False):
        from core.pipeline import FaceRecognitionPipeline
        p = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)
        p._initialized = True
        p.store = MagicMock()
        p.store.employee_exists.return_value = exists
        p.store.get_employee_points.return_value = [
            {"employee_uuid": "uuid-emp1", "full_name": "A"},
            {"employee_uuid": "uuid-emp1", "full_name": "A"},
            {"employee_uuid": "uuid-emp1", "full_name": "A"},
        ]
        p.store.add_multiple_embeddings.return_value = ["p1"]
        p.detector = MagicMock()
        p.recognizer = MagicMock()
        p.recognizer.extract_embedding.return_value = SimpleNamespace(embedding=_unit(1))
        return p

    def _imgs(self, n=1):
        return [np.zeros((100, 100, 3), np.uint8) for _ in range(n)]

    def test_zero_faces_rejected(self):
        p = self._pipeline()
        p.detector.detect.return_value = []
        ok, _ = p.register_employee("EMP1", "A", self._imgs())
        self.assertFalse(ok)
        p.store.add_multiple_embeddings.assert_not_called()

    def test_multiple_faces_rejected(self):
        p = self._pipeline()
        p.detector.detect.return_value = [_face(), _face()]
        ok, _ = p.register_employee("EMP1", "A", self._imgs())
        self.assertFalse(ok)
        p.recognizer.extract_embedding.assert_not_called()

    def test_small_background_face_is_ignored(self):
        """Người đứng xa phía sau không làm hỏng ảnh mà bước chụp đã chấp nhận."""
        from core.face_detector import DetectedFace

        p = self._pipeline()
        main = _face()
        behind = DetectedFace(bbox=np.array([300, 10, 350, 60]), landmarks=np.zeros((5, 2)), score=0.9)
        p.detector.detect.return_value = [main, behind]
        ok, msg = p.register_employee("EMP1", "A", self._imgs())
        self.assertTrue(ok, msg)
        self.assertIs(p.recognizer.extract_embedding.call_args.args[1], main)

    def test_crowded_photo_is_explained(self):
        p = self._pipeline()
        p.detector.detect.return_value = [_face(), _face()]
        ok, msg = p.register_employee("EMP1", "A", self._imgs(4))
        self.assertFalse(ok)
        self.assertIn("4 ảnh có nhiều người", msg)

    def test_capture_and_registration_use_the_same_rule(self):
        import application.workers.enrollment_worker as worker
        import core.pipeline as pipeline

        self.assertIs(worker.pick_main_face, pipeline.pick_main_face)

    def test_single_face_accepted(self):
        p = self._pipeline()
        p.detector.detect.return_value = [_face()]
        ok, msg = p.register_employee("EMP1", "A", self._imgs())
        self.assertTrue(ok, msg)

    def test_invalid_ids_rejected(self):
        p = self._pipeline()
        for bad in ["", "   ", "EMP 01", "a/b", "x" * 33, "../evil"]:
            ok, _ = p.register_employee(bad, "A", self._imgs())
            self.assertFalse(ok, bad)
        ok, _ = p.register_employee("EMP1", "   ", self._imgs())
        self.assertFalse(ok)

    def test_duplicate_id_rejected_by_default(self):
        p = self._pipeline(exists=True)
        p.detector.detect.return_value = [_face()]
        ok, msg = p.register_employee("EMP1", "A", self._imgs())
        self.assertFalse(ok)
        self.assertIn("đã tồn tại", msg)
        p.store.add_multiple_embeddings.assert_not_called()

    def test_allow_existing_appends_with_offset(self):
        p = self._pipeline(exists=True)
        p.detector.detect.return_value = [_face()]
        ok, _ = p.register_employee("EMP1", "A", self._imgs(), allow_existing=True)
        self.assertTrue(ok)
        self.assertEqual(p.store.add_multiple_embeddings.call_args.kwargs["start_index"], 3)


class TestValidationModule(unittest.TestCase):
    def test_validate_employee_id(self):
        from core.validation import validate_employee_id
        self.assertTrue(validate_employee_id("EMP_001-a")[0])
        self.assertFalse(validate_employee_id("EMP 001")[0])

    def test_start_gui_uses_format_check(self):
        from start import validate_employee_input
        ok, _ = validate_employee_input("EMP 01", "A", set())
        self.assertFalse(ok)


# ----------------------------------------------------------------------
# 5. Chọn ngưỡng
# ----------------------------------------------------------------------
class TestSelectThreshold(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        gen = np.clip(rng.normal(0.7, 0.08, 300), 0, 1)
        imp = np.clip(rng.normal(0.1, 0.08, 3000), 0, 1)
        self.sims = np.concatenate([gen, imp])
        self.labels = np.concatenate([np.ones(300, int), np.zeros(3000, int)])

    def test_far_criterion_respects_target(self):
        from evaluation.select_threshold import select_threshold
        m = select_threshold(self.labels, self.sims, "far", 0.001)
        self.assertLessEqual(m["far"], 0.001)
        self.assertGreater(m["tar"], 0.95)

    def test_eer_and_youden_in_gap(self):
        from evaluation.select_threshold import select_threshold
        for c in ("eer", "youden"):
            thr = select_threshold(self.labels, self.sims, c)["threshold"]
            self.assertTrue(0.2 < thr < 0.6, (c, thr))


if __name__ == "__main__":
    unittest.main()
