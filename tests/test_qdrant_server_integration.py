"""
OLPAI Phase 5 — Integration tests for Qdrant Server mode (Docker / remote).

These tests connect to a real Qdrant server (configured via QDRANT_TEST_HOST /
QDRANT_TEST_PORT, defaulting to 127.0.0.1:6333) using an isolated temporary
collection name that is ALWAYS deleted in tearDown.

If Qdrant is not reachable, the entire test class is skipped cleanly so offline
test runs stay green.

Run manually with Docker Qdrant running:
    docker compose -f deployment/docker-compose.yml up -d
    python -m pytest tests/test_qdrant_server_integration.py -v
"""

import os
import sys
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

QDRANT_TEST_HOST = os.getenv("QDRANT_TEST_HOST", "127.0.0.1")
QDRANT_TEST_PORT = int(os.getenv("QDRANT_TEST_PORT", "6333"))
QDRANT_TEST_TIMEOUT = float(os.getenv("QDRANT_TEST_TIMEOUT", "2.0"))
# [ADD] Khi =1 (trên CI), thiếu Qdrant phải báo LỖI chứ không được skip → tránh CI "xanh giả".
QDRANT_TEST_REQUIRED = os.getenv("QDRANT_TEST_REQUIRED", "0").strip() == "1"


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _qdrant_server_available() -> bool:
    try:
        from qdrant_client import QdrantClient

        client = QdrantClient(
            host=QDRANT_TEST_HOST,
            port=QDRANT_TEST_PORT,
            timeout=QDRANT_TEST_TIMEOUT,
        )
        client.get_collections()
        return True
    except Exception:
        return False


_SERVER_UP = _qdrant_server_available()
if QDRANT_TEST_REQUIRED and not _SERVER_UP:
    raise RuntimeError(
        f"QDRANT_TEST_REQUIRED=1 nhưng không kết nối được Qdrant tại "
        f"{QDRANT_TEST_HOST}:{QDRANT_TEST_PORT}"
    )


@unittest.skipUnless(
    _SERVER_UP,
    f"Qdrant server not reachable at {QDRANT_TEST_HOST}:{QDRANT_TEST_PORT}",
)
class TestQdrantServerIntegration(unittest.TestCase):
    def setUp(self):
        from core.config import config
        from core.vector_store import VectorStore

        self.config = config
        self.collection_name = f"test_olpai_srv_{uuid.uuid4().hex[:10]}"
        self.patches = [
            patch.object(config, "QDRANT_MODE", "server"),
            patch.object(config, "QDRANT_HOST", QDRANT_TEST_HOST),
            patch.object(config, "QDRANT_PORT", QDRANT_TEST_PORT),
            patch.object(config, "QDRANT_URL", ""),
            patch.object(config, "QDRANT_TIMEOUT", 5.0),
            patch.object(config, "QDRANT_COLLECTION", self.collection_name),
            patch.object(config, "INSIGHTFACE_MODEL", "buffalo_l"),
            patch.object(config, "SIMILARITY_THRESHOLD", 0.5),
            patch.object(config, "AMBIGUITY_GAP", 0.05),
            patch.object(config, "TOP_K", 5),
        ]
        for p in self.patches:
            p.start()

        self.store = VectorStore()
        self.store.initialize()

    def tearDown(self):
        # [FIX] VectorStore tạo 2 collection: "<name>" (vector) và "<name>_meta" (metadata
        # thế hệ nhân viên). Xóa MỌI collection bắt đầu bằng prefix test để không để
        # lại rác trên Qdrant server dùng chung (bản cũ chỉ xóa collection chính).
        try:
            client = self.store._client
            if client is not None:
                for c in client.get_collections().collections:
                    if c.name.startswith(self.collection_name):
                        client.delete_collection(c.name)
        except Exception:
            pass
        for p in reversed(self.patches):
            p.stop()

    def test_server_roundtrip_add_match_list_delete(self):
        v1, v2 = _unit_vec(11), _unit_vec(12)
        pids = self.store.add_multiple_embeddings("EMP_SRV_01", "Server User", [v1, v2])
        self.assertEqual(len(pids), 2)

        emps = self.store.get_all_employees()
        self.assertEqual(len(emps), 1)
        self.assertEqual(emps[0]["employee_id"], "EMP_SRV_01")
        self.assertEqual(emps[0]["sample_count"], 2)

        best, status = self.store.match_with_status(v1)
        self.assertEqual(status, "recognized")
        self.assertIsNotNone(best)
        self.assertEqual(best.employee_id, "EMP_SRV_01")

        # Unknown face
        best_u, status_u = self.store.match_with_status(_unit_vec(999))
        self.assertEqual(status_u, "unknown")
        self.assertIsNone(best_u)

        deleted = self.store.delete_employee("EMP_SRV_01")
        self.assertGreaterEqual(deleted, 2)
        self.assertEqual(self.store.get_all_employees(), [])

    def test_server_ensure_collection_is_idempotent_and_preserves_data(self):
        self.store.add_embedding("EMP_KEEP", "Keep User", _unit_vec(21))
        before = self.store.count()
        self.assertGreaterEqual(before, 1)

        # Calling _ensure_collection again must validate and keep existing vectors.
        self.store._ensure_collection()
        self.assertEqual(self.store.count(), before)

    def test_server_model_version_mismatch_raises_without_deleting(self):
        from core.vector_store import CollectionConfigError

        self.store.add_embedding("EMP_MODEL", "Model User", _unit_vec(31))
        before = self.store.count()

        with patch.object(self.config, "INSIGHTFACE_MODEL", "buffalo_s"):
            with self.assertRaises(CollectionConfigError):
                self.store._ensure_collection()

        self.assertEqual(self.store.count(), before)


if __name__ == "__main__":
    unittest.main()
