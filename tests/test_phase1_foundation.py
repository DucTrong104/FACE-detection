"""
Unit tests for Phase 1 Foundation:
  - Centralized OLPAI_DATA_DIR resolution & write check
  - Qdrant Server initialization, error propagation, and clean shutdown
  - Four-state structured RegistrationStatus & EmployeeService mapping
  - Dependency separation & CI workflow sanity
"""

import sys
import tempfile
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
from core.config import BASE_DIR as CONFIG_BASE_DIR, config, ensure_dir_writable, resolve_data_dir
from core.pipeline import FaceRecognitionPipeline, RegistrationStatus
from core.vector_store import VectorStore, VectorStoreUnavailableError


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


class TestDataDirResolution(unittest.TestCase):
    def test_priority_order(self):
        # 1. OLPAI_DATA_DIR overrides Windows frozen and Docker (use real temp abs path for cross-platform CI)
        with tempfile.TemporaryDirectory() as tmp_override:
            override_path = Path(tmp_override).resolve()
            p1 = resolve_data_dir(
                env={
                    "OLPAI_DATA_DIR": str(override_path),
                    "LOCALAPPDATA": "C:/Users/Test/AppData/Local",
                    "OLPAI_ENV": "docker",
                },
                is_frozen=True,
                platform_name="nt",
                docker_env_exists=True,
            )
            self.assertEqual(p1, override_path)

        # 2. Windows packaged mode -> %LOCALAPPDATA%\OLPAI
        p2 = resolve_data_dir(
            env={"LOCALAPPDATA": "C:/Users/Test/AppData/Local"},
            is_frozen=True,
            platform_name="nt",
            docker_env_exists=False,
        )
        self.assertEqual(p2, Path("C:/Users/Test/AppData/Local") / "OLPAI")

        # 3. Docker mode -> /app/data
        p3 = resolve_data_dir(
            env={"OLPAI_ENV": "docker"},
            is_frozen=False,
            platform_name="posix",
            docker_env_exists=True,
        )
        self.assertEqual(p3, Path("/app/data"))

        # 4. Development mode -> <BASE_DIR>/data
        p4 = resolve_data_dir(
            env={},
            is_frozen=False,
            platform_name="nt",
            docker_env_exists=False,
        )
        self.assertEqual(p4, (CONFIG_BASE_DIR / "data").resolve())

    def test_ensure_dir_writable_preserves_existing_files(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            target = Path(td) / "subdata"
            target.mkdir()
            existing = target / "keep.txt"
            existing.write_text("important", encoding="utf-8")

            ensure_dir_writable(target)
            self.assertEqual(existing.read_text(encoding="utf-8"), "important")

    def test_nt_explicit_drive_path_preserved_cross_platform(self):
        p_win = resolve_data_dir(
            env={"OLPAI_DATA_DIR": "D:/custom_olpai"},
            is_frozen=True,
            platform_name="nt",
            docker_env_exists=True,
        )
        self.assertEqual(p_win, Path("D:/custom_olpai"))

        p_rel = resolve_data_dir(
            env={"OLPAI_DATA_DIR": "custom_rel"},
            is_frozen=False,
            platform_name="nt",
            docker_env_exists=False,
        )
        self.assertEqual(p_rel, (CONFIG_BASE_DIR / "custom_rel").resolve())


class TestQdrantServerLifecycle(unittest.TestCase):
    def test_server_mode_unreachable_raises_unavailable(self):
        store = VectorStore()
        with patch.object(config, "QDRANT_MODE", "server"), \
             patch.object(config, "QDRANT_URL", ""), \
             patch.object(config, "QDRANT_HOST", "127.0.0.1"), \
             patch.object(config, "QDRANT_PORT", 59999), \
             patch("qdrant_client.QdrantClient", side_effect=ConnectionError("refused")):
            with self.assertRaises(VectorStoreUnavailableError):
                store.initialize()
        self.assertFalse(store._initialized)

    def test_server_mode_success_and_clean_close(self):
        fake_client = MagicMock()
        fake_client.get_collections.return_value = MagicMock(collections=[])
        fake_client.collection_exists.return_value = True

        store = VectorStore()
        with patch.object(config, "QDRANT_MODE", "server"), \
             patch.object(config, "QDRANT_URL", "http://qdrant:6333"), \
             patch.object(config, "QDRANT_TIMEOUT", 5.0), \
             patch.object(config, "QDRANT_API_KEY", None), \
             patch("qdrant_client.QdrantClient", return_value=fake_client) as mock_cls:
            store.initialize()
            mock_cls.assert_called_once_with(url="http://qdrant:6333", api_key=None, timeout=5.0)
            self.assertGreaterEqual(fake_client.get_collections.call_count, 1)
            self.assertTrue(store._initialized)
            store.close()
            fake_client.close.assert_called_once()
            self.assertFalse(store._initialized)


class TestStructuredRegistrationOutcome(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.data_dir = Path(self.tmp_dir.name) / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.patches = [
            patch.object(config, "DATA_DIR", str(self.data_dir)),
            patch.object(config, "QDRANT_COLLECTION", "test_phase1_reg"),
            patch.object(config, "INSIGHTFACE_MODEL", "buffalo_l"),
        ]
        for p in self.patches:
            p.start()

        self.store = VectorStore()
        self.store._client = QdrantClient(":memory:")
        self.store._ensure_collection()
        self.store._initialized = True

        self.pipeline = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)
        self.pipeline._initialized = True
        self.pipeline.store = self.store
        self.pipeline.detector = MagicMock()
        self.pipeline.recognizer = MagicMock()

        self.resources = ResourceContainer(
            db_path=str(self.data_dir / "attendance.db"),
            pipeline_factory=lambda: self.pipeline,
        )
        self.resources.initialize()
        self.service = EmployeeService(self.resources)

    def tearDown(self):
        self.resources.shutdown()
        for p in reversed(self.patches):
            p.stop()
        self.tmp_dir.cleanup()

    def test_four_registration_statuses(self):
        v1, v2 = _unit_vec(101), _unit_vec(102)

        # 1. ACTIVATED
        res_ok = self.service.register_employee(
            "EMP01", "Nguyen Van A", images=[], min_samples=2, embeddings=[v1, v2]
        )
        self.assertTrue(res_ok.ok)
        self.assertEqual(res_ok.data["registration_status"], RegistrationStatus.ACTIVATED.value)
        self.assertTrue(res_ok.data["is_activated"])

        # 2. FAILED_NOT_ACTIVATED (write fails before activation)
        real_add = self.store.add_embedding
        cnt = {"n": 0}

        def fail_second(*args, **kwargs):
            cnt["n"] += 1
            if cnt["n"] == 2:
                raise RuntimeError("write aborted")
            return real_add(*args, **kwargs)

        v3, v4 = _unit_vec(103), _unit_vec(104)
        with patch.object(self.store, "add_embedding", side_effect=fail_second):
            res_fail = self.service.register_employee(
                "EMP01", "Nguyen Van A", images=[], min_samples=2, embeddings=[v3, v4], replace_existing=True
            )
        self.assertFalse(res_fail.ok)
        self.assertEqual(res_fail.error_code, "FAILED_NOT_ACTIVATED")
        self.assertFalse(res_fail.data["is_activated"])

        # 3. ACTIVATED_GC_INCOMPLETE (activation succeeds, old cleanup fails)
        v5, v6 = _unit_vec(105), _unit_vec(106)
        with patch.object(self.store, "delete_points", side_effect=RuntimeError("gc failed")):
            res_gc = self.service.register_employee(
                "EMP01", "Nguyen Van A", images=[], min_samples=2, embeddings=[v5, v6], replace_existing=True
            )
        self.assertFalse(res_gc.ok)
        self.assertEqual(res_gc.error_code, "ACTIVATED_GC_INCOMPLETE")
        self.assertTrue(res_gc.data["is_activated"])
        self.assertTrue(res_gc.data["warning"])
        self.assertEqual(self.store.gc_retired_generations(employee_id="EMP01"), 2)

        # 4. INDETERMINATE (activation write fails AND readback cannot verify state)
        v7, v8 = _unit_vec(107), _unit_vec(108)
        real_upsert_meta = self.store.upsert_employee_meta
        real_get_meta = self.store.get_employee_meta
        state = {"activation_attempted": False}

        def upsert_fail_on_activate(emp_id, payload, *args, **kwargs):
            if payload.get("lifecycle_state") == "generation_ready" and payload.get("staging_generation") is None:
                state["activation_attempted"] = True
                raise RuntimeError("activation net drop")
            return real_upsert_meta(emp_id, payload, *args, **kwargs)

        def get_fail_on_readback(emp_id, *args, **kwargs):
            if state["activation_attempted"]:
                raise RuntimeError("readback unavailable")
            return real_get_meta(emp_id, *args, **kwargs)

        with patch.object(self.store, "upsert_employee_meta", side_effect=upsert_fail_on_activate), \
             patch.object(self.store, "get_employee_meta", side_effect=get_fail_on_readback):
            res_ind = self.service.register_employee(
                "EMP01", "Nguyen Van A", images=[], min_samples=2, embeddings=[v7, v8], replace_existing=True
            )
        self.assertFalse(res_ind.ok)
        self.assertEqual(res_ind.error_code, "INDETERMINATE")
        self.assertEqual(res_ind.data["registration_status"], RegistrationStatus.INDETERMINATE.value)
        self.assertFalse(res_ind.data["is_activated"])


class TestDependencyAndCISetup(unittest.TestCase):
    def test_dependency_files_and_ci_exist(self):
        for rel in (
            "requirements.txt",
            "requirements-ui.txt",
            "requirements-dev.txt",
            "requirements-docker.txt",
            ".github/workflows/ci.yml",
        ):
            self.assertTrue((CONFIG_BASE_DIR / rel).exists(), f"Missing {rel}")

        docker_reqs = (CONFIG_BASE_DIR / "requirements-docker.txt").read_text(encoding="utf-8")
        self.assertIn("opencv-python-headless", docker_reqs)
        self.assertNotIn("opencv-python>=", docker_reqs)


if __name__ == "__main__":
    unittest.main()
