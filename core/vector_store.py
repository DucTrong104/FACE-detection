"""
Module quản lý Vector Database sử dụng Qdrant.

Chức năng:
  - Tạo collection lưu vector khuôn mặt nhân viên
  - Thêm / cập nhật / xóa embedding theo employee_id
  - Tìm kiếm top-k vector gần nhất (cosine similarity)
  - Lưu metadata đi kèm mỗi vector (employee_id, tên, model_version...)

Cấu trúc mỗi point trong Qdrant:
  {
    "id": <uuid>,
    "vector": [0.12, -0.34, ...],   # 512 chiều, đã L2-normalize
    "payload": {
      "employee_id": "EMP001",
      "full_name": "Nguyen Van A",
      "sample_index": 0,            # nhân viên có thể có nhiều mẫu
      "model_version": "buffalo_l",
      "created_at": "2026-12-08T..."
    }
  }
"""

import hashlib
import os
import struct
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
import numpy as np
from loguru import logger

from core.config import config
from core.validation import normalize_employee_id


_PROCESS_REGISTRATION_LOCK = threading.RLock()
_HELD_FILE_LOCK_DEPTH: Dict[str, int] = {}


@contextmanager
def acquire_registration_lock(
    lock_dir: Optional[str] = None,
    timeout_sec: float = 30.0,
    poll_interval_sec: float = 0.05,
):
    """
    Khóa đồng bộ đăng ký nhân viên ở cả mức luồng (RLock) và mức tiến trình (byte-range lock),
    hỗ trợ gọi lồng nhau (re-entrant) an toàn trong cùng tiến trình trên Windows.

    Lưu ý kỹ thuật trên Windows & Qdrant:
      - `msvcrt.locking` khóa vùng byte [0, 1) theo từng file descriptor: nếu mở `fd` thứ hai
        trong cùng tiến trình sẽ tự xung đột với `fd` đầu. Vì vậy bộ đếm `_HELD_FILE_LOCK_DEPTH`
        (được bảo vệ bởi `_PROCESS_REGISTRATION_LOCK`) đảm bảo mỗi tiến trình chỉ giữ đúng 1 `fd`
        vật lý tại một thời điểm và cho phép re-entrant an toàn.
      - File được mở bằng `os.O_CREAT | os.O_RDWR` (không dùng append), đảm bảo kích thước >= 1 byte
        và luôn `os.lseek(fd, 0, os.SEEK_SET)` về đúng byte 0 trước cả khi khóa lẫn mở khóa.
      - Khi `QDRANT_MODE=local`, `QdrantClient(path=...)` vốn đã giữ khóa độc quyền trên
        `qdrant_storage/.lock` trong suốt vòng đời client; khóa này bổ trợ cho đa luồng trong
        cùng tiến trình, truy cập tuần tự giữa các tiến trình local, và đa tiến trình `QDRANT_MODE=server`.
    """
    target_dir = Path(lock_dir or config.DATA_DIR).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    lock_path = (target_dir / ".registration.lock").resolve()
    lock_key = str(lock_path)

    with _PROCESS_REGISTRATION_LOCK:
        depth = _HELD_FILE_LOCK_DEPTH.get(lock_key, 0)
        if depth > 0:
            _HELD_FILE_LOCK_DEPTH[lock_key] = depth + 1
            try:
                yield
            finally:
                _HELD_FILE_LOCK_DEPTH[lock_key] = depth
            return

        flags = os.O_CREAT | os.O_RDWR
        fd = os.open(lock_key, flags, 0o600)
        locked = False
        try:
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"0")

            deadline = time.monotonic() + max(0.1, float(timeout_sec))
            if os.name == "nt":
                import msvcrt

                while True:
                    os.lseek(fd, 0, os.SEEK_SET)
                    try:
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError as exc:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Không thể lấy khóa đăng ký sau {timeout_sec:.1f}s ({lock_path}): {exc}"
                            ) from exc
                        time.sleep(poll_interval_sec)
            else:
                import fcntl

                while True:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        locked = True
                        break
                    except BlockingIOError as exc:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Không thể lấy khóa đăng ký sau {timeout_sec:.1f}s ({lock_path}): {exc}"
                            ) from exc
                        time.sleep(poll_interval_sec)

            _HELD_FILE_LOCK_DEPTH[lock_key] = 1
            yield
        finally:
            _HELD_FILE_LOCK_DEPTH.pop(lock_key, None)
            if locked:
                try:
                    if os.name == "nt":
                        import msvcrt

                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError as exc:
                    logger.warning(f"Không thể nhả khóa file đăng ký ({lock_path}): {exc}")
            try:
                os.close(fd)
            except OSError:
                pass


class CollectionConfigError(RuntimeError):
    """Collection Qdrant có cấu hình vector/model không khớp với cấu hình hiện tại."""


class VectorStoreUnavailableError(RuntimeError):
    """Lỗi hạ tầng khi truy vấn hoặc kết nối tới Qdrant (không phải NO_MATCH)."""


class VectorStoreMetadataError(RuntimeError):
    """Lỗi hạ tầng hoặc thiếu/hỏng metadata thế hệ nhân viên (không phải NO_MATCH)."""


class GenerationInconsistencyError(RuntimeError):
    """Snapshot nhận diện không nhất quán với metadata đang hoạt động."""


LIFECYCLE_STAGING_NEW = "staging_new"
LIFECYCLE_GENERATION_READY = "generation_ready"
LIFECYCLE_LEGACY = "legacy"
LIFECYCLE_MIGRATING = "migrating"
LIFECYCLE_MIGRATION_FAILED = "migration_failed"
LIFECYCLE_DELETING = "deleting"
LIFECYCLE_UNCERTAIN = "uncertain"
# Máy chủ trung tâm từ chối đăng ký: giữ dữ liệu để đối chiếu nhưng không nhận diện
LIFECYCLE_LOCKED = "locked"

VALID_LIFECYCLE_STATES = frozenset({
    LIFECYCLE_STAGING_NEW,
    LIFECYCLE_GENERATION_READY,
    LIFECYCLE_LEGACY,
    LIFECYCLE_MIGRATING,
    LIFECYCLE_MIGRATION_FAILED,
    LIFECYCLE_DELETING,
    LIFECYCLE_UNCERTAIN,
    LIFECYCLE_LOCKED,
})


def meta_point_id(employee_id: str) -> str:
    """Deterministic UUIDv5 point ID cho bản ghi metadata của một nhân viên."""
    norm_id = normalize_employee_id(employee_id)
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"olpai:employee_meta:{norm_id}"))


def _pack_bytes(data: bytes) -> bytes:
    return struct.pack("<I", len(data)) + data


def _pack_str(value: str) -> bytes:
    return _pack_bytes(value.encode("utf-8"))


def compute_generation_digest(records: List[Dict[str, Any]], expected_dim: Optional[int] = None) -> str:
    """
    Tính SHA-256 canonical digest trên dữ liệu đã đọc lại từ Qdrant.
    Mỗi record cần: point_id, employee_id, employee_uuid, generation_id,
    sample_index, model_version, embedding_dim, vector.
    """
    if not records:
        raise ValueError("Không thể tính generation_digest cho danh sách rỗng.")

    dim_req = int(expected_dim or config.EMBEDDING_DIM)
    canonical_rows = []
    for rec in records:
        pid = str(uuid.UUID(str(rec["point_id"])))
        emp_id = normalize_employee_id(str(rec["employee_id"]))
        emp_uuid = str(uuid.UUID(str(rec["employee_uuid"])))
        gen_id = str(rec["generation_id"])
        sample_idx = int(rec["sample_index"])
        model_ver = str(rec["model_version"])
        vec = np.asarray(rec["vector"], dtype="<f4").reshape(-1)
        if vec.shape[0] != dim_req:
            raise ValueError(f"Vector của point {pid} có {vec.shape[0]} chiều, cần {dim_req}.")
        if not np.all(np.isfinite(vec)):
            raise ValueError(f"Vector của point {pid} chứa NaN/Inf.")
        norm = float(np.linalg.norm(vec))
        if abs(norm - 1.0) > 1e-2 or norm < 1e-6:
            raise ValueError(f"Vector của point {pid} không phải unit-norm (norm={norm:.4f}).")
        canonical_rows.append((pid, emp_id, emp_uuid, gen_id, sample_idx, model_ver, dim_req, vec))

    canonical_rows.sort(key=lambda r: r[0])
    h = hashlib.sha256()
    for pid, emp_id, emp_uuid, gen_id, sample_idx, model_ver, emb_dim, vec in canonical_rows:
        h.update(_pack_str(pid))
        h.update(_pack_str(emp_id))
        h.update(_pack_str(emp_uuid))
        h.update(_pack_str(gen_id))
        h.update(struct.pack("<q", sample_idx))
        h.update(_pack_str(model_ver))
        h.update(struct.pack("<I", emb_dim))
        h.update(_pack_bytes(vec.tobytes()))
    return h.hexdigest()


@dataclass
class SearchResult:
    """Kết quả tìm kiếm từ Qdrant."""

    employee_id: str        # mã nhân viên
    full_name: str          # tên nhân viên
    similarity: float       # cosine similarity [0, 1]
    point_id: str           # ID của point trong Qdrant
    payload: Dict[str, Any] # toàn bộ metadata

    @property
    def is_confident(self) -> bool:
        """Có vượt ngưỡng nhận diện không."""
        return self.similarity >= config.SIMILARITY_THRESHOLD


class VectorStore:
    """
    Quản lý toàn bộ thao tác với Qdrant vector database.

    Qdrant lưu dữ liệu persistent trên đĩa (thư mục qdrant_storage/).
    Khởi động lại server không mất dữ liệu.
    """

    VECTOR_DIM = config.EMBEDDING_DIM
    DISTANCE = "Cosine"       # metric tìm kiếm
    SCROLL_PAGE = 256
    # Snapshot metadata được dùng lại giữa các khuôn mặt. Mọi thao tác ghi qua lớp này xóa cache ngay;
    # TTL chỉ để thấy thay đổi từ tiến trình khác khi dùng Qdrant server.
    SNAPSHOT_TTL_SEC = 2.0
    # Lấy dư ứng viên rồi lọc thế hệ đang hoạt động trong Python (nhanh hơn nhiều so với
    # bộ lọc MatchAny hàng trăm phần tử của Qdrant Local).
    MATCH_CANDIDATES = 50

    def __init__(self):
        self._client = None
        self._initialized = False
        self._client_lock = threading.RLock()

    def _get_client_lock(self) -> threading.RLock:
        """Trả về khóa RLock bảo vệ thao tác Qdrant client nội bộ (hỗ trợ cả __new__)."""
        lock = getattr(self, "_client_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._client_lock = lock
        return lock

    def initialize(self) -> None:
        """
        Kết nối Qdrant theo chế độ cấu hình trong .env:
          - local  : lưu file trên đĩa, không cần Docker  ← mặc định
          - memory : chỉ trong RAM, mất khi tắt           ← test nhanh
          - server : kết nối Docker/server                ← production
        """
        with self._get_client_lock():
            if self._initialized:
                return

            try:
                from qdrant_client import QdrantClient
                import os

                mode = config.QDRANT_MODE.lower()

                if mode == "memory":
                    # Chạy trong RAM, không lưu gì ra đĩa
                    self._client = QdrantClient(":memory:")
                    logger.info("Qdrant chạy ở chế độ IN-MEMORY (dữ liệu mất khi tắt)")

                elif mode == "local":
                    # Lưu file trên đĩa tại QDRANT_LOCAL_PATH
                    storage_path = os.path.abspath(config.QDRANT_LOCAL_PATH)
                    os.makedirs(storage_path, exist_ok=True)
                    self._client = QdrantClient(path=storage_path)
                    logger.info(f"Qdrant chạy ở chế độ LOCAL → {storage_path}")

                else:
                    # Kết nối server (Docker / Qdrant Server)
                    timeout = getattr(config, "QDRANT_TIMEOUT", 10.0)
                    api_key = getattr(config, "QDRANT_API_KEY", None)
                    url = getattr(config, "QDRANT_URL", "")
                    if url:
                        self._client = QdrantClient(url=url, api_key=api_key, timeout=timeout)
                        endpoint_label = url
                    else:
                        self._client = QdrantClient(
                            host=config.QDRANT_HOST,
                            port=config.QDRANT_PORT,
                            api_key=api_key,
                            timeout=timeout,
                        )
                        endpoint_label = f"{config.QDRANT_HOST}:{config.QDRANT_PORT}"
                    self._client.get_collections()  # kiểm tra kết nối khi startup
                    logger.info(f"Qdrant kết nối SERVER tại {endpoint_label}")

                logger.success(f"Qdrant sẵn sàng (mode={mode})")

                # Tạo collection nếu chưa có
                self._ensure_collection()
                self._initialized = True

            except Exception as e:
                logger.error(f"Không thể khởi tạo Qdrant: {e}")
                if config.QDRANT_MODE.lower() == "server":
                    logger.info("Server mode: hãy chạy docker compose up -d qdrant")
                    raise VectorStoreUnavailableError(f"Qdrant server không khả dụng: {e}") from e
                raise

    def _invalidate_snapshot(self) -> None:
        self._snapshot_epoch = getattr(self, "_snapshot_epoch", 0) + 1
        self._snapshot_cache = None

    def _get_recognition_snapshot(self, fresh: bool = False):
        """Snapshot nhận diện có cache; `fresh=True` buộc đọc lại từ Qdrant."""
        cached = getattr(self, "_snapshot_cache", None)
        if not fresh and cached is not None and time.monotonic() - cached[0] < self.SNAPSHOT_TTL_SEC:
            return cached[1]
        epoch = getattr(self, "_snapshot_epoch", 0)
        started = time.monotonic()
        snapshot = self._build_recognition_snapshot()
        with self._get_client_lock():
            # Có thao tác ghi xen giữa lúc đang đọc → không lưu snapshot có thể đã cũ
            if epoch == getattr(self, "_snapshot_epoch", 0):
                self._snapshot_cache = (started, snapshot)
        return snapshot

    def _meta_collection_name(self) -> str:
        return f"{config.QDRANT_COLLECTION}_meta"

    def _ensure_meta_collection(self) -> None:
        """Tạo collection metadata không vector (`employees_meta`) nếu chưa tồn tại."""
        with self._get_client_lock():
            meta_name = self._meta_collection_name()
            collections = [c.name for c in self._client.get_collections().collections]
            if meta_name not in collections:
                self._client.create_collection(
                    collection_name=meta_name,
                    vectors_config={},
                )
                logger.info(f"Đã tạo metadata collection: '{meta_name}'")

    def _ensure_collection(self) -> None:
        """
        Tạo collection mới nếu chưa tồn tại; nếu đã tồn tại thì kiểm tra cấu hình
        (unnamed vector, kích thước chiều, khoảng cách Cosine và phiên bản model).
        Không bao giờ tự động xóa collection hiện có khi không khớp cấu hình.
        """
        from qdrant_client.models import VectorParams, Distance

        with self._get_client_lock():
            name = config.QDRANT_COLLECTION
            collections = [c.name for c in self._client.get_collections().collections]

            if name not in collections:
                # Tạo collection mới với unnamed vector (size=EMBEDDING_DIM, cosine)
                self._client.create_collection(
                    collection_name=name,
                    vectors_config=VectorParams(
                        size=self.VECTOR_DIM,
                        distance=Distance.COSINE,
                    ),
                )
                logger.info(f"Đã tạo collection: '{name}' (size={self.VECTOR_DIM}, cosine)")
                self._ensure_meta_collection()
                return

            info = self._client.get_collection(name)
            self._validate_vector_params(info.config.params.vectors)
            self._validate_model_version()
            self._ensure_meta_collection()

            count = self._client.count(name).count
            logger.info(f"Collection '{name}' đã tồn tại ({count} vectors) — cấu hình hợp lệ")

    def _validate_vector_params(self, vc: Any) -> None:
        """Kiểm tra cấu hình vector của collection có khớp kích thước chiều và Cosine không."""
        name = config.QDRANT_COLLECTION
        hint = (
            f"Hãy backup rồi xóa thủ công collection '{name}', hoặc đặt "
            f"QDRANT_COLLECTION=<tên_mới> trong .env để dùng collection khác."
        )

        if isinstance(vc, dict):
            raise CollectionConfigError(
                f"Collection '{name}' dùng named vectors {list(vc.keys())}, "
                f"hệ thống cần unnamed vector. {hint}"
            )

        size = getattr(vc, "size", None)
        if size != self.VECTOR_DIM:
            raise CollectionConfigError(
                f"Collection '{name}' có vector size={size}, cần {self.VECTOR_DIM}. {hint}"
            )

        distance = str(getattr(vc, "distance", ""))
        # Distance là Enum (vd: Distance.COSINE / "Cosine") → so sánh không phân biệt hoa thường
        if "cosine" not in distance.lower():
            raise CollectionConfigError(
                f"Collection '{name}' dùng distance={distance}, cần Cosine. {hint}"
            )

    def _validate_model_version(self) -> None:
        """Kiểm tra vector đã lưu được sinh bởi cùng model với cấu hình hiện tại."""
        with self._get_client_lock():
            points, _ = self._client.scroll(
                collection_name=config.QDRANT_COLLECTION,
                limit=1,
                with_payload=True,
                with_vectors=False,
            )
        if not points:
            return  # collection rỗng → model nào cũng được

        stored = (points[0].payload or {}).get("model_version")
        if stored and stored != config.INSIGHTFACE_MODEL:
            raise CollectionConfigError(
                f"Collection '{config.QDRANT_COLLECTION}' chứa vector của model "
                f"'{stored}', nhưng cấu hình hiện tại là '{config.INSIGHTFACE_MODEL}'. "
                f"Không thể trộn embedding khác model. Hãy đặt "
                f"QDRANT_COLLECTION=employees_{config.INSIGHTFACE_MODEL} trong .env "
                f"và đăng ký lại, hoặc trả INSIGHTFACE_MODEL về '{stored}'."
            )

    def _validate_embedding(self, embedding: np.ndarray) -> np.ndarray:
        """
        Kiểm tra một vector trước khi ghi vào Qdrant:
          - đúng số chiều cấu hình
          - không chứa NaN/Inf, không phải vector 0
          - chuẩn hóa L2 về độ dài đơn vị.
        """
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vec.shape[0] != self.VECTOR_DIM:
            raise ValueError(
                f"Embedding có {vec.shape[0]} chiều, cần {self.VECTOR_DIM} "
                f"(model={config.INSIGHTFACE_MODEL})."
            )
        if not np.all(np.isfinite(vec)):
            raise ValueError("Embedding chứa NaN/Inf, từ chối lưu.")
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            raise ValueError("Embedding là vector 0, từ chối lưu.")
        return vec / norm

    # ------------------------------------------------------------------
    # THÊM / XÓA / CẬP NHẬT
    # ------------------------------------------------------------------

    def add_embedding(
        self,
        employee_id: str,
        full_name: str,
        embedding: np.ndarray,
        sample_index: int = 0,
        extra_payload: Optional[Dict[str, Any]] = None,
        point_id: Optional[str] = None,
    ) -> str:
        """Lưu một vector embedding của nhân viên vào Qdrant."""
        if not self._initialized:
            self.initialize()

        from qdrant_client.models import PointStruct

        employee_id = normalize_employee_id(employee_id)
        embedding = self._validate_embedding(embedding)

        point_id = point_id or str(uuid.uuid4())

        payload = {
            "employee_id": employee_id,
            "full_name": full_name,
            "sample_index": sample_index,
            "model_version": config.INSIGHTFACE_MODEL,
            "embedding_dim": int(embedding.shape[0]),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        if extra_payload:
            # Không cho extra_payload ghi đè các trường lõi (employee_id, model_version...).
            for k, v in extra_payload.items():
                payload.setdefault(k, v)

        with self._get_client_lock():
            self._client.upsert(
                collection_name=config.QDRANT_COLLECTION,
                points=[
                    PointStruct(
                        id=point_id,
                        vector=embedding.tolist(),
                        payload=payload,
                    )
                ],
            )
            self._invalidate_snapshot()

        logger.debug(
            f"Đã lưu embedding | "
            f"employee={employee_id} | "
            f"sample={sample_index} | "
            f"point_id={point_id}"
        )
        return point_id

    def add_multiple_embeddings(
        self,
        employee_id: str,
        full_name: str,
        embeddings: List[np.ndarray],
        start_index: int = 0,
        extra_payload: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """
        Lưu nhiều mẫu embedding cho một nhân viên cùng lúc.
        Khuyến nghị đăng ký 3–5 mẫu: thẳng mặt, nghiêng trái, nghiêng phải,
        ngước lên, cúi xuống.

        Args:
            start_index: Chỉ số bắt đầu khi thêm mẫu bổ sung cho nhân viên đã có.
            extra_payload: Metadata dùng chung cho tất cả mẫu (vd: employee_uuid nội bộ).

        Returns:
            Danh sách point_id đã lưu.
        """
        employee_id = normalize_employee_id(employee_id)
        shared_payload = dict(extra_payload) if extra_payload else {}
        shared_payload.setdefault("employee_uuid", str(uuid.uuid4()))

        point_ids = []
        try:
            for i, emb in enumerate(embeddings):
                planned_pid = str(uuid.uuid4())
                # Track planned_pid before upsert so rollback also cleans up if upsert
                # persisted the point and then raised/timed out.
                point_ids.append(planned_pid)
                returned_pid = self.add_embedding(
                    employee_id,
                    full_name,
                    emb,
                    sample_index=start_index + i,
                    extra_payload=shared_payload,
                    point_id=planned_pid,
                )
                if returned_pid != planned_pid:
                    point_ids[-1] = returned_pid
        except Exception as write_exc:
            logger.error(
                f"Lỗi khi ghi mẫu cho {employee_id} (đã thử ghi {len(point_ids)}/{len(embeddings)}): {write_exc}. "
                f"Tiến hành hoàn tác..."
            )
            rollback_errors = []
            for pid in point_ids:
                try:
                    self.delete_point(pid)
                except Exception as rb_exc:
                    rollback_errors.append((pid, rb_exc))
            if rollback_errors:
                logger.critical(
                    f"Hoàn tác không hoàn toàn cho {employee_id}! "
                    f"Các point chưa xóa được: {rollback_errors}"
                )
            raise

        logger.info(
            f"Đã lưu {len(point_ids)} mẫu cho nhân viên {employee_id} ({full_name})"
        )
        return point_ids

    def delete_employee(self, employee_id: str) -> int:
        """
        Xóa toàn bộ vector của một nhân viên.

        Returns:
            Số lượng point đã xóa.
        """
        if not self._initialized:
            self.initialize()

        from qdrant_client.models import Filter, FieldCondition, MatchValue

        employee_id = normalize_employee_id(employee_id)
        existing = self.get_all_employee_points_raw(employee_id)
        count = len(existing)

        if count == 0:
            logger.warning(f"Không tìm thấy vector của nhân viên {employee_id}")
            return 0

        with self._get_client_lock():
            self._client.delete(
                collection_name=config.QDRANT_COLLECTION,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="employee_id",
                            match=MatchValue(value=employee_id),
                        )
                    ]
                ),
            )
            self._invalidate_snapshot()

        logger.info(f"Đã xóa {count} vector của nhân viên {employee_id}")
        return count

    def delete_points(self, point_ids: List[str]) -> None:
        """Xóa một danh sách point theo point_id trong một thao tác batch duy nhất."""
        if not point_ids:
            return
        if not self._initialized:
            self.initialize()

        with self._get_client_lock():
            self._client.delete(
                collection_name=config.QDRANT_COLLECTION,
                points_selector=list(point_ids),
            )
            self._invalidate_snapshot()
        logger.debug(f"Đã xóa {len(point_ids)} points")

    def delete_point(self, point_id: str) -> None:
        """Xóa một point cụ thể theo point_id."""
        if not self._initialized:
            self.initialize()

        with self._get_client_lock():
            self._client.delete(
                collection_name=config.QDRANT_COLLECTION,
                points_selector=[point_id],
            )
            self._invalidate_snapshot()
        logger.debug(f"Đã xóa point: {point_id}")

    # ------------------------------------------------------------------
    # TÌM KIẾM
    # ------------------------------------------------------------------

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        query_filter: Any = None,
    ) -> List[SearchResult]:
        """
        Tìm kiếm top-k khuôn mặt gần nhất theo cosine similarity.

        Args:
            query_embedding: Vector 512 chiều cần tìm (đã L2-normalize).
            top_k: Số kết quả trả về. Mặc định dùng config.TOP_K.
            score_threshold: Chỉ trả về kết quả có similarity >= ngưỡng này.
                             Mặc định dùng config.SIMILARITY_THRESHOLD.
            query_filter: Bộ lọc Qdrant tùy chọn (ví dụ chỉ lọc active generations).

        Returns:
            Danh sách SearchResult sắp xếp theo similarity giảm dần.
        """
        if not self._initialized:
            try:
                self.initialize()
            except Exception as e:
                raise VectorStoreUnavailableError(f"Qdrant chưa sẵn sàng: {e}") from e

        if self._client is None:
            raise VectorStoreUnavailableError("Qdrant client đã đóng hoặc chưa khởi tạo.")

        k = top_k or config.TOP_K
        threshold = score_threshold if score_threshold is not None \
            else config.SIMILARITY_THRESHOLD

        try:
            kwargs: Dict[str, Any] = {
                "collection_name": config.QDRANT_COLLECTION,
                "query": query_embedding.tolist(),
                "limit": k,
                "score_threshold": threshold,
                "with_payload": True,
            }
            if query_filter is not None:
                kwargs["query_filter"] = query_filter

            with self._get_client_lock():
                result = self._client.query_points(**kwargs)

            results = []
            for hit in result.points:
                payload = hit.payload or {}
                results.append(SearchResult(
                    employee_id=payload.get("employee_id", "unknown"),
                    full_name=payload.get("full_name", "Unknown"),
                    similarity=float(hit.score),
                    point_id=str(hit.id),
                    payload=payload,
                ))

            return results

        except Exception as e:
            logger.error(f"Lỗi khi tìm kiếm Qdrant: {e}")
            raise VectorStoreUnavailableError(f"Lỗi truy vấn Qdrant: {e}") from e

    def find_best_match(
        self,
        query_embedding: np.ndarray,
    ) -> Optional[SearchResult]:
        """
        Trả về kết quả khớp tốt nhất duy nhất (None nếu Unknown/Ambiguous).
        Giữ nguyên API cũ; logic thật nằm ở match_with_status().
        """
        best, _status = self.match_with_status(query_embedding)
        return best

    def _build_recognition_snapshot(self) -> Tuple[Dict[str, Dict[str, Any]], List[str], List[str]]:
        """
        Tạo snapshot nhất quán từ `employees_meta` và các điểm legacy chưa có metadata.
        Returns: (meta_by_emp, active_generations, legacy_or_migrating_emp_ids)
        """
        from qdrant_client.models import Filter, IsEmptyCondition, PayloadField

        metas = self.get_all_employee_meta()
        meta_by_emp: Dict[str, Dict[str, Any]] = {}
        active_gens: List[str] = []
        legacy_ids: List[str] = []

        for m in metas:
            eid = normalize_employee_id(str(m.get("employee_id", "")))
            if not eid:
                continue
            meta_by_emp[eid] = m
            state = m.get("lifecycle_state")
            if state == LIFECYCLE_GENERATION_READY:
                ag = m.get("active_generation")
                if ag:
                    active_gens.append(str(ag))
            elif state in (LIFECYCLE_LEGACY, LIFECYCLE_MIGRATING, LIFECYCLE_MIGRATION_FAILED):
                legacy_ids.append(eid)

        # Kiểm tra các point legacy (không có generation_id) chưa có bản ghi metadata
        try:
            legacy_points = self._scroll_all(
                scroll_filter=Filter(
                    must=[IsEmptyCondition(is_empty=PayloadField(key="generation_id"))]
                )
            )
        except Exception as exc:
            raise VectorStoreUnavailableError(f"Không thể đọc danh sách legacy points: {exc}") from exc

        for p in legacy_points:
            eid = normalize_employee_id(str((p.payload or {}).get("employee_id", "")))
            if eid and eid not in meta_by_emp and eid not in legacy_ids:
                legacy_ids.append(eid)

        return meta_by_emp, active_gens, legacy_ids

    def _build_active_query_filter(
        self,
        active_gens: List[str],
        legacy_ids: List[str],
    ) -> Optional[Any]:
        from qdrant_client.models import (
            FieldCondition,
            Filter,
            IsEmptyCondition,
            MatchAny,
            PayloadField,
        )

        branches = []
        if active_gens:
            branches.append(
                FieldCondition(
                    key="generation_id",
                    match=MatchAny(any=list(active_gens)),
                )
            )
        if legacy_ids:
            branches.append(
                Filter(
                    must=[
                        FieldCondition(
                            key="employee_id",
                            match=MatchAny(any=list(legacy_ids)),
                        ),
                        IsEmptyCondition(is_empty=PayloadField(key="generation_id")),
                    ]
                )
            )

        if not branches:
            # Empty allowlist: still executes Qdrant query_points so infra errors surface
            return Filter(
                must=[FieldCondition(key="generation_id", match=MatchAny(any=[]))]
            )
        if len(branches) == 1:
            b = branches[0]
            return b if isinstance(b, Filter) else Filter(must=[b])
        return Filter(should=branches)

    def match_with_status(
        self,
        query_embedding: np.ndarray,
    ) -> Tuple[Optional[SearchResult], str]:
        """
        Tìm kết quả khớp tốt nhất chỉ trên active generation (và legacy hợp lệ),
        kèm kiểm tra nhất quán snapshot trước và sau truy vấn (bounded retry = 1).
        """
        if not self._initialized:
            try:
                self.initialize()
            except Exception as e:
                raise VectorStoreUnavailableError(f"Qdrant chưa sẵn sàng: {e}") from e

        if self._client is None:
            raise VectorStoreUnavailableError("Qdrant client đã đóng hoặc chưa khởi tạo.")

        threshold = config.SIMILARITY_THRESHOLD

        for attempt in range(2):
            # Lần thử lại luôn đọc snapshot mới, phòng khi cache vừa bị tiến trình khác làm cũ
            snapshot = self._get_recognition_snapshot(fresh=attempt > 0)
            meta_by_emp = snapshot[0]
            results = self._search_active(query_embedding, snapshot, threshold)

            if not results:
                return None, "unknown"

            best = results[0]

            for other in results[1:]:
                if other.employee_id != best.employee_id:
                    gap = best.similarity - other.similarity
                    if gap < config.AMBIGUITY_GAP:
                        logger.warning(
                            f"Kết quả không rõ ràng: "
                            f"{best.employee_id}({best.similarity:.3f}) vs "
                            f"{other.employee_id}({other.similarity:.3f}), "
                            f"gap={gap:.3f}"
                        )
                        return None, "ambiguous"
                    break

            # Kiểm tra nhất quán sau truy vấn: tránh trả về kết quả từ thế hệ vừa bị thay thế/xóa
            best_eid = normalize_employee_id(best.employee_id)
            hit_gen = (best.payload or {}).get("generation_id")
            cur_meta = self.get_employee_meta(best_eid)
            prev_meta = meta_by_emp.get(best_eid)

            if cur_meta is None:
                if hit_gen is not None:
                    if attempt == 0:
                        continue
                    raise GenerationInconsistencyError(
                        f"Phát hiện generation point không có metadata cho '{best_eid}'."
                    )
                if prev_meta is not None:
                    if attempt == 0:
                        continue
                    raise GenerationInconsistencyError(
                        f"Metadata của '{best_eid}' bị xóa trong khi truy vấn."
                    )
            else:
                cur_state = cur_meta.get("lifecycle_state")
                cur_gen = cur_meta.get("active_generation")
                prev_ver = prev_meta.get("state_version") if prev_meta else None
                cur_ver = cur_meta.get("state_version")
                if hit_gen is not None:
                    if cur_state != LIFECYCLE_GENERATION_READY or cur_gen != hit_gen or (prev_ver is not None and cur_ver != prev_ver):
                        if attempt == 0:
                            continue
                        raise GenerationInconsistencyError(
                            f"Thế hệ '{hit_gen}' của '{best_eid}' không còn active (state={cur_state})."
                        )
                else:
                    if cur_state not in (LIFECYCLE_LEGACY, LIFECYCLE_MIGRATING, LIFECYCLE_MIGRATION_FAILED):
                        if attempt == 0:
                            continue
                        raise GenerationInconsistencyError(
                            f"Point legacy của '{best_eid}' không khớp trạng thái hiện tại ({cur_state})."
                        )

            return best, "recognized"

        raise GenerationInconsistencyError("Không thể xác lập snapshot nhận diện nhất quán sau retry.")

    def _search_active(
        self,
        query_embedding: np.ndarray,
        snapshot: Tuple[Dict[str, Dict[str, Any]], List[str], List[str]],
        threshold: float,
    ) -> List[SearchResult]:
        """Các mẫu đang hoạt động có similarity >= threshold, giảm dần."""
        _, active_gens, legacy_ids = snapshot
        limit = max(self.MATCH_CANDIDATES, config.TOP_K)
        raw = self.search(query_embedding, top_k=limit, score_threshold=threshold)

        gens, legacy = set(active_gens), set(legacy_ids)
        active = []
        for r in raw:
            gen = r.payload.get("generation_id")
            if gen in gens if gen is not None else normalize_employee_id(r.employee_id) in legacy:
                active.append(r)

        distinct = {normalize_employee_id(r.employee_id) for r in active}
        if len(raw) < limit or len(distinct) >= 2:
            return active  # đã thấy hết ứng viên, hoặc đủ người thứ hai để xét mơ hồ

        # Hiếm gặp: quá nhiều mẫu đứng đầu là của một người hoặc của thế hệ đã nghỉ → truy vấn có lọc
        return self.search(
            query_embedding,
            top_k=limit,
            score_threshold=threshold,
            query_filter=self._build_active_query_filter(active_gens, legacy_ids),
        )

    def find_duplicate_employees(self, threshold: Optional[float] = None) -> List[Dict[str, Any]]:
        """
        Quét toàn bộ nhân viên đang hoạt động, trả về các cặp mã khác nhau có khuôn mặt giống nhau
        (similarity cao nhất giữa hai người >= threshold), giảm dần theo độ giống.
        """
        if not self._initialized:
            self.initialize()
        thr = config.SIMILARITY_THRESHOLD if threshold is None else float(threshold)
        _, active_gens, legacy_ids = self._get_recognition_snapshot(fresh=True)
        gens, legacy = set(active_gens), set(legacy_ids)

        vectors: List[np.ndarray] = []
        owners: List[str] = []
        names: Dict[str, str] = {}
        offset = None
        while True:
            with self._get_client_lock():
                points, offset = self._client.scroll(
                    collection_name=config.QDRANT_COLLECTION,
                    with_payload=True,
                    with_vectors=True,
                    limit=self.SCROLL_PAGE,
                    offset=offset,
                )
            for p in points:
                payload = p.payload or {}
                eid = normalize_employee_id(str(payload.get("employee_id", "")))
                gen = payload.get("generation_id")
                if eid and (gen in gens if gen is not None else eid in legacy):
                    vectors.append(np.asarray(p.vector, dtype=np.float32))
                    owners.append(eid)
                    names[eid] = str(payload.get("full_name", ""))
            if offset is None:
                break
        if not vectors:
            return []

        mat = np.stack(vectors)
        owner_arr = np.array(owners)
        best: Dict[Tuple[str, str], float] = {}
        for eid in sorted(names):
            mine = owner_arr == eid
            sims = (mat[mine] @ mat.T).max(axis=0)
            for j in np.flatnonzero((sims >= thr) & ~mine):
                key = (eid, owners[j]) if eid < owners[j] else (owners[j], eid)
                best[key] = max(best.get(key, -1.0), float(sims[j]))
        return [
            {
                "employee_id_1": a,
                "full_name_1": names[a],
                "employee_id_2": b,
                "full_name_2": names[b],
                "similarity": sim,
            }
            for (a, b), sim in sorted(best.items(), key=lambda kv: -kv[1])
        ]

    def find_duplicate_identity(
        self,
        query_embedding: np.ndarray,
        exclude_employee_id: Optional[str] = None,
        score_threshold: Optional[float] = None,
    ) -> Optional[SearchResult]:
        """Kiểm tra embedding có trùng khuôn mặt với nhân viên khác đang hoạt động trong Qdrant không."""
        if not self._initialized:
            try:
                self.initialize()
            except Exception as e:
                raise VectorStoreUnavailableError(f"Qdrant chưa sẵn sàng: {e}") from e

        if self._client is None:
            raise VectorStoreUnavailableError("Qdrant client đã đóng hoặc chưa khởi tạo.")

        norm_exclude = normalize_employee_id(exclude_employee_id) if exclude_employee_id else None
        threshold = score_threshold if score_threshold is not None else config.SIMILARITY_THRESHOLD

        _, active_gens, legacy_ids = self._build_recognition_snapshot()
        q_filter = self._build_active_query_filter(active_gens, legacy_ids)
        if q_filter is not None and norm_exclude:
            from qdrant_client.models import FieldCondition, Filter, MatchValue

            must_not = list(getattr(q_filter, "must_not", None) or [])
            must_not.append(
                FieldCondition(key="employee_id", match=MatchValue(value=norm_exclude))
            )
            q_filter = Filter(
                must=getattr(q_filter, "must", None),
                should=getattr(q_filter, "should", None),
                must_not=must_not,
            )

        hits = self.search(
            query_embedding,
            top_k=max(config.TOP_K, 20),
            score_threshold=threshold,
            query_filter=q_filter,
        )
        for hit in hits:
            hit_eid = normalize_employee_id(hit.employee_id)
            if norm_exclude and hit_eid == norm_exclude:
                continue
            return hit
        return None

    # ------------------------------------------------------------------
    # QUẢN LÝ METADATA THẾ HỆ (employees_meta) & GC
    # ------------------------------------------------------------------

    def get_employee_meta(self, employee_id: str) -> Optional[Dict[str, Any]]:
        """Đọc bản ghi metadata cho một nhân viên từ `employees_meta`."""
        if not self._initialized:
            self.initialize()
        norm_id = normalize_employee_id(employee_id)
        pid = meta_point_id(norm_id)
        try:
            with self._get_client_lock():
                records = self._client.retrieve(
                    collection_name=self._meta_collection_name(),
                    ids=[pid],
                    with_payload=True,
                    with_vectors=False,
                )
            if not records:
                return None
            return dict(records[0].payload or {})
        except Exception as exc:
            raise VectorStoreMetadataError(f"Lỗi đọc metadata cho '{norm_id}': {exc}") from exc

    def get_all_employee_meta(self) -> List[Dict[str, Any]]:
        """Đọc toàn bộ bản ghi metadata trong `employees_meta`."""
        if not self._initialized:
            self.initialize()
        meta_name = self._meta_collection_name()
        out: List[Dict[str, Any]] = []
        offset = None
        try:
            with self._get_client_lock():
                while True:
                    points, offset = self._client.scroll(
                        collection_name=meta_name,
                        with_payload=True,
                        with_vectors=False,
                        limit=self.SCROLL_PAGE,
                        offset=offset,
                    )
                    for p in points:
                        if p.payload:
                            out.append(dict(p.payload))
                    if offset is None:
                        return out
        except Exception as exc:
            raise VectorStoreMetadataError(f"Lỗi đọc toàn bộ metadata: {exc}") from exc

    def upsert_employee_meta(self, employee_id: str, payload: Dict[str, Any]) -> None:
        """Ghi nguyên tử 1 điểm metadata xác định vào `employees_meta`."""
        if not self._initialized:
            self.initialize()
        from qdrant_client.models import PointStruct

        norm_id = normalize_employee_id(employee_id)
        pid = meta_point_id(norm_id)
        data = dict(payload)
        data["employee_id"] = norm_id
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        with self._get_client_lock():
            self._client.upsert(
                collection_name=self._meta_collection_name(),
                points=[PointStruct(id=pid, vector={}, payload=data)],
            )
            self._invalidate_snapshot()

    def delete_employee_meta(self, employee_id: str) -> None:
        """Xóa điểm metadata của nhân viên khỏi `employees_meta`."""
        if not self._initialized:
            self.initialize()
        pid = meta_point_id(employee_id)
        with self._get_client_lock():
            self._client.delete(
                collection_name=self._meta_collection_name(),
                points_selector=[pid],
            )
            self._invalidate_snapshot()

    def get_all_employee_points_raw(self, employee_id: str) -> List[Dict[str, Any]]:
        """Đọc toàn bộ point (mọi thế hệ) của một nhân viên (dùng cho GC/xóa/migration)."""
        if not self._initialized:
            self.initialize()
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        norm_id = normalize_employee_id(employee_id)
        results = self._scroll_all(
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="employee_id",
                        match=MatchValue(value=norm_id),
                    )
                ]
            ),
        )
        return [
            {"point_id": str(r.id), **(r.payload or {})}
            for r in results
        ]

    def verify_generation_points(
        self,
        employee_id: str,
        generation_id: str,
        expected_point_ids: List[str],
        expected_uuid: Optional[str] = None,
    ) -> Tuple[str, List[str]]:
        """
        Đọc lại các vector đã lưu cho `generation_id`, kiểm tra toàn vẹn
        (đủ point ID, không trùng, liên tục sample_index, chuẩn L2, finite)
        và trả về `(generation_digest, sorted_point_ids)`.
        """
        if not self._initialized:
            self.initialize()
        norm_id = normalize_employee_id(employee_id)
        expected_set = set(expected_point_ids)
        if len(expected_set) != len(expected_point_ids) or not expected_set:
            raise ValueError("Danh sách expected_point_ids rỗng hoặc chứa ID trùng lặp.")

        with self._get_client_lock():
            records = self._client.retrieve(
                collection_name=config.QDRANT_COLLECTION,
                ids=list(expected_point_ids),
                with_payload=True,
                with_vectors=True,
            )
        if len(records) != len(expected_set):
            found_ids = {str(r.id) for r in records}
            missing = sorted(expected_set - found_ids)
            raise RuntimeError(
                f"Thiếu {len(missing)}/{len(expected_set)} vector khi hậu kiểm thế hệ '{generation_id}': {missing}"
            )

        digest_rows: List[Dict[str, Any]] = []
        seen_indices = set()
        seen_uuids = set()
        for r in records:
            pid = str(r.id)
            p = r.payload or {}
            if normalize_employee_id(str(p.get("employee_id", ""))) != norm_id:
                raise RuntimeError(f"Point {pid} sai employee_id ({p.get('employee_id')}).")
            if str(p.get("generation_id", "")) != str(generation_id):
                raise RuntimeError(f"Point {pid} sai generation_id ({p.get('generation_id')}).")
            eu = p.get("employee_uuid")
            if not eu:
                raise RuntimeError(f"Point {pid} thiếu employee_uuid.")
            if expected_uuid and str(eu) != str(expected_uuid):
                raise RuntimeError(f"Point {pid} sai employee_uuid ({eu} != {expected_uuid}).")
            seen_uuids.add(str(eu))
            sidx = int(p.get("sample_index", -1))
            seen_indices.add(sidx)
            digest_rows.append({
                "point_id": pid,
                "employee_id": norm_id,
                "employee_uuid": str(eu),
                "generation_id": str(generation_id),
                "sample_index": sidx,
                "model_version": str(p.get("model_version", config.INSIGHTFACE_MODEL)),
                "embedding_dim": int(p.get("embedding_dim", self.VECTOR_DIM)),
                "vector": r.vector,
            })

        if len(seen_uuids) != 1:
            raise RuntimeError(f"employee_uuid không đồng nhất trong thế hệ '{generation_id}': {seen_uuids}")
        if seen_indices != set(range(len(expected_set))):
            raise RuntimeError(
                f"sample_index không liên tục trong thế hệ '{generation_id}': {sorted(seen_indices)}"
            )

        digest = compute_generation_digest(digest_rows, expected_dim=self.VECTOR_DIM)
        return digest, sorted(expected_set)

    # ------------------------------------------------------------------
    # TRUY VẤN THÔNG TIN
    # ------------------------------------------------------------------

    def get_employee_points(self, employee_id: str) -> List[Dict[str, Any]]:
        """
        Lấy các point đang hoạt động (active generation hoặc legacy) của nhân viên.
        Giữ nguyên chữ ký 1 tham số để tương thích hoàn toàn với các caller & test double cũ.
        """
        if not self._initialized:
            self.initialize()

        norm_id = normalize_employee_id(employee_id)
        meta = self.get_employee_meta(norm_id)
        raw_points = self.get_all_employee_points_raw(norm_id)

        if meta is not None:
            state = meta.get("lifecycle_state")
            if state == LIFECYCLE_DELETING:
                return []
            if state == LIFECYCLE_GENERATION_READY:
                ag = meta.get("active_generation")
                return [p for p in raw_points if p.get("generation_id") == ag]
            if state in (LIFECYCLE_LEGACY, LIFECYCLE_MIGRATING, LIFECYCLE_MIGRATION_FAILED):
                return [p for p in raw_points if p.get("generation_id") is None]
            if state == LIFECYCLE_STAGING_NEW:
                return []
            if state == LIFECYCLE_UNCERTAIN:
                ag = meta.get("active_generation")
                return [p for p in raw_points if p.get("generation_id") == ag] if ag else []
            return []

        # Không có metadata: chỉ trả về các điểm legacy (không có generation_id);
        # các điểm có generation_id nhưng thiếu metadata là orphan → fail-closed ([]).
        return [p for p in raw_points if p.get("generation_id") is None]

    def gc_retired_generations(self, employee_id: str) -> int:
        """
        Thu gom các thế hệ đã nghỉ (retired_generations) cho nhân viên ở trạng thái generation_ready.
        Fail-closed: không xóa nếu metadata thiếu, không active, hoặc không có active_point_ids.
        """
        if not self._initialized:
            self.initialize()

        norm_id = normalize_employee_id(employee_id)
        meta = self.get_employee_meta(norm_id)
        if not meta:
            raise VectorStoreMetadataError(f"Thiếu metadata khi GC cho '{norm_id}'; từ chối xóa.")
        if meta.get("lifecycle_state") != LIFECYCLE_GENERATION_READY:
            raise VectorStoreMetadataError(
                f"Không thể GC khi trạng thái của '{norm_id}' là '{meta.get('lifecycle_state')}'."
            )
        active_gen = meta.get("active_generation")
        active_pids = set(meta.get("active_point_ids") or [])
        if not active_gen or not active_pids:
            raise VectorStoreMetadataError(f"Metadata active của '{norm_id}' không hợp lệ; từ chối GC.")

        retired = [str(g) for g in (meta.get("retired_generations") or []) if g and str(g) != str(active_gen)]
        if not retired:
            return 0

        raw_points = self.get_all_employee_points_raw(norm_id)
        to_delete = [
            p["point_id"]
            for p in raw_points
            if p.get("generation_id") in retired
            and p.get("point_id") not in active_pids
            and p.get("generation_id") != active_gen
        ]
        if to_delete:
            self.delete_points(to_delete)

        # Kiểm tra xem các retired_generations đã sạch hoàn toàn chưa
        remaining_raw = self.get_all_employee_points_raw(norm_id)
        still_present_gens = {
            str(p.get("generation_id"))
            for p in remaining_raw
            if p.get("generation_id") in retired
        }
        updated_meta = dict(meta)
        updated_meta["retired_generations"] = sorted(still_present_gens)
        self.upsert_employee_meta(norm_id, updated_meta)
        return len(to_delete)

    def gc_abandoned_staging(self, employee_id: str, now: Optional[datetime] = None) -> int:
        """
        Dọn các staging generation đã hết hạn lease (`staging_expires_at < now`)
        khi nhân viên không ở trạng thái `uncertain`.
        """
        if not self._initialized:
            self.initialize()

        norm_id = normalize_employee_id(employee_id)
        meta = self.get_employee_meta(norm_id)
        if not meta:
            return 0
        if meta.get("lifecycle_state") == LIFECYCLE_UNCERTAIN:
            return 0

        stg_gen = meta.get("staging_generation")
        exp_str = meta.get("staging_expires_at")
        if not stg_gen or not exp_str or stg_gen == meta.get("active_generation"):
            return 0

        cur_dt = now or datetime.now(timezone.utc)
        exp_dt = datetime.fromisoformat(str(exp_str))
        if exp_dt.tzinfo is None:
            exp_dt = exp_dt.replace(tzinfo=timezone.utc)
        if cur_dt <= exp_dt:
            return 0

        raw_points = self.get_all_employee_points_raw(norm_id)
        active_pids = set(meta.get("active_point_ids") or [])
        to_delete = [
            p["point_id"]
            for p in raw_points
            if p.get("generation_id") == stg_gen and p.get("point_id") not in active_pids
        ]
        if to_delete:
            self.delete_points(to_delete)

        if meta.get("lifecycle_state") == LIFECYCLE_STAGING_NEW:
            remaining = [p for p in self.get_all_employee_points_raw(norm_id) if p.get("generation_id") == stg_gen]
            if not remaining:
                self.delete_employee_meta(norm_id)
        else:
            updated = dict(meta)
            updated["staging_generation"] = None
            updated["staging_op_id"] = None
            updated["staging_expires_at"] = None
            self.upsert_employee_meta(norm_id, updated)
        return len(to_delete)

    def migrate_legacy_employee(self, employee_id: str) -> bool:
        """
        Chuyển đổi an toàn nhân viên legacy (chưa có generation_id) sang `generation_ready`
        mà không xóa dữ liệu cũ cho tới khi thế hệ mới đã xác minh & kích hoạt.
        """
        if not self._initialized:
            self.initialize()

        norm_id = normalize_employee_id(employee_id)
        existing_meta = self.get_employee_meta(norm_id)
        if existing_meta and existing_meta.get("lifecycle_state") == LIFECYCLE_GENERATION_READY:
            return True

        from qdrant_client.models import Filter, FieldCondition, MatchValue

        with self._get_client_lock():
            raw_scroll = self._client.scroll(
                collection_name=config.QDRANT_COLLECTION,
                scroll_filter=Filter(
                    must=[FieldCondition(key="employee_id", match=MatchValue(value=norm_id))]
                ),
                with_payload=True,
                with_vectors=True,
                limit=self.SCROLL_PAGE,
            )[0]
        legacy_recs = [r for r in raw_scroll if (r.payload or {}).get("generation_id") is None]
        if not legacy_recs:
            return False

        emp_uuid = next(
            (str((r.payload or {}).get("employee_uuid")) for r in legacy_recs if (r.payload or {}).get("employee_uuid")),
            str(uuid.uuid4()),
        )
        full_name = str((legacy_recs[0].payload or {}).get("full_name", "")).strip()
        old_pids = [str(r.id) for r in legacy_recs]
        prev_ver = int((existing_meta or {}).get("state_version", 0))

        self.upsert_employee_meta(
            norm_id,
            {
                "employee_id": norm_id,
                "employee_uuid": emp_uuid,
                "full_name": full_name,
                "active_generation": None,
                "active_point_ids": [],
                "expected_count": 0,
                "generation_digest": None,
                "staging_generation": None,
                "staging_op_id": None,
                "retired_generations": [],
                "state_version": prev_ver + 1,
                "lifecycle_state": LIFECYCLE_MIGRATING,
                "last_committed_op_id": None,
                "model_version": config.INSIGHTFACE_MODEL,
            },
        )

        mig_gen = str(uuid.uuid4())
        op_id = str(uuid.uuid4())
        try:
            vectors = [np.asarray(r.vector, dtype=np.float32) for r in legacy_recs]
            new_pids = self.add_multiple_embeddings(
                norm_id,
                full_name,
                vectors,
                start_index=0,
                extra_payload={"employee_uuid": emp_uuid, "generation_id": mig_gen},
            )
            digest, sorted_pids = self.verify_generation_points(
                norm_id, mig_gen, new_pids, expected_uuid=emp_uuid
            )
            self.upsert_employee_meta(
                norm_id,
                {
                    "employee_id": norm_id,
                    "employee_uuid": emp_uuid,
                    "full_name": full_name,
                    "active_generation": mig_gen,
                    "active_point_ids": sorted_pids,
                    "expected_count": len(sorted_pids),
                    "generation_digest": digest,
                    "staging_generation": None,
                    "staging_op_id": None,
                    "retired_generations": [],
                    "state_version": prev_ver + 2,
                    "lifecycle_state": LIFECYCLE_GENERATION_READY,
                    "last_committed_op_id": op_id,
                    "model_version": config.INSIGHTFACE_MODEL,
                },
            )
            # Chỉ xóa legacy point cũ sau khi thế hệ mới đã kích hoạt thành công
            self.delete_points(old_pids)
            return True
        except Exception as exc:
            logger.error(f"Migration thất bại cho '{norm_id}': {exc}")
            self.upsert_employee_meta(
                norm_id,
                {
                    "employee_id": norm_id,
                    "employee_uuid": emp_uuid,
                    "full_name": full_name,
                    "active_generation": None,
                    "active_point_ids": [],
                    "expected_count": 0,
                    "generation_digest": None,
                    "staging_generation": mig_gen,
                    "staging_op_id": op_id,
                    "retired_generations": [],
                    "state_version": prev_ver + 2,
                    "lifecycle_state": LIFECYCLE_MIGRATION_FAILED,
                    "last_committed_op_id": None,
                    "model_version": config.INSIGHTFACE_MODEL,
                },
            )
            return False

    # ------------------------------------------------------------------
    # Đồng bộ với máy chủ trung tâm
    # ------------------------------------------------------------------

    def get_active_vectors(self, employee_id: str) -> List[np.ndarray]:
        """Vector của thế hệ đang hoạt động, theo thứ tự mẫu."""
        meta = self.get_employee_meta(employee_id) or {}
        ids = list(meta.get("active_point_ids") or [])
        if not ids:
            return []
        with self._get_client_lock():
            points = self._client.retrieve(
                collection_name=config.QDRANT_COLLECTION, ids=ids, with_payload=True, with_vectors=True
            )
        points.sort(key=lambda p: (p.payload or {}).get("sample_index", 0))
        return [np.asarray(p.vector, dtype=np.float32) for p in points]

    def apply_central_employee(
        self,
        employee_id: str,
        employee_uuid: str,
        full_name: str,
        generation_id: str,
        embeddings: List[np.ndarray],
    ) -> bool:
        """
        Ghi hồ sơ do máy chủ trung tâm phân phối, thay mọi dữ liệu cũ của mã này.
        Chạy lại sau khi bị ngắt giữa chừng vẫn cho kết quả đúng. Trả về False nếu đã có sẵn.
        """
        eid = normalize_employee_id(employee_id)
        with acquire_registration_lock():
            meta = self.get_employee_meta(eid) or {}
            if (
                meta.get("lifecycle_state") == LIFECYCLE_GENERATION_READY
                and meta.get("active_generation") == generation_id
                and meta.get("full_name") == full_name
            ):
                return False
            previous = self.get_all_employee_points_raw(eid)
            # Điểm dở dang của chính thế hệ này (lần ghi trước bị ngắt); thế hệ cũ vẫn phục vụ tới khi kích hoạt
            self.delete_points([p["point_id"] for p in previous if p.get("generation_id") == generation_id])
            ids = self.add_multiple_embeddings(
                eid, full_name, embeddings,
                extra_payload={"employee_uuid": employee_uuid, "generation_id": generation_id},
            )
            digest, sorted_ids = self.verify_generation_points(eid, generation_id, ids, expected_uuid=employee_uuid)
            self.upsert_employee_meta(eid, {
                "employee_uuid": employee_uuid,
                "full_name": full_name,
                "active_generation": generation_id,
                "active_point_ids": sorted_ids,
                "expected_count": len(sorted_ids),
                "generation_digest": digest,
                "staging_generation": None,
                "staging_op_id": None,
                "staging_expires_at": None,
                "retired_generations": [],
                "state_version": int(meta.get("state_version", 0)) + 1,
                "lifecycle_state": LIFECYCLE_GENERATION_READY,
                "last_committed_op_id": None,
                "model_version": config.INSIGHTFACE_MODEL,
            })
            self.delete_points([p["point_id"] for p in previous if p.get("generation_id") != generation_id])
        return True

    def lock_employee(self, employee_id: str, employee_uuid: str) -> bool:
        """Ngừng nhận diện nhân viên bị máy chủ từ chối. Bỏ qua nếu mã đã thuộc về người khác."""
        with acquire_registration_lock():
            meta = self.get_employee_meta(employee_id)
            if meta is None or meta.get("employee_uuid") != employee_uuid:
                return False
            meta.update(lifecycle_state=LIFECYCLE_LOCKED, state_version=int(meta.get("state_version", 0)) + 1)
            self.upsert_employee_meta(employee_id, meta)
        return True

    def remove_central_employee(self, employee_id: str, employee_uuid: str) -> bool:
        """Xóa khuôn mặt của nhân viên đã bị vô hiệu hóa trên máy chủ."""
        with acquire_registration_lock():
            meta = self.get_employee_meta(employee_id)
            if meta is None or meta.get("employee_uuid") != employee_uuid:
                return False
            self.delete_employee(employee_id)
            self.delete_employee_meta(employee_id)
        return True

    def employee_exists(self, employee_id: str, include_unnormalized: bool = False) -> bool:
        """Kiểm tra mã nhân viên đã tồn tại trong Qdrant hay chưa."""
        if not self._initialized:
            self.initialize()

        from qdrant_client.models import Filter, FieldCondition, MatchValue

        norm_id = normalize_employee_id(employee_id)
        with self._get_client_lock():
            points, _ = self._client.scroll(
                collection_name=config.QDRANT_COLLECTION,
                scroll_filter=Filter(
                    must=[FieldCondition(key="employee_id", match=MatchValue(value=norm_id))]
                ),
                limit=1,
                with_payload=False,
                with_vectors=False,
            )
            if points:
                return True

            if include_unnormalized:
                for p in self._scroll_all():
                    raw_eid = (p.payload or {}).get("employee_id")
                    if raw_eid and normalize_employee_id(str(raw_eid)) == norm_id:
                        return True
        return False

    def _scroll_all(self, scroll_filter: Any = None) -> List[Any]:
        """Duyệt toàn bộ point bằng phân trang (next_page_offset)."""
        out: List[Any] = []
        offset = None
        with self._get_client_lock():
            while True:
                points, offset = self._client.scroll(
                    collection_name=config.QDRANT_COLLECTION,
                    scroll_filter=scroll_filter,
                    with_payload=True,
                    with_vectors=False,
                    limit=self.SCROLL_PAGE,
                    offset=offset,
                )
                out.extend(points)
                if offset is None:
                    return out

    def get_all_employees(self) -> List[Dict[str, str]]:
        """
        Lấy danh sách nhân viên đang hoạt động (không trùng lặp, không tính bản ghi staging/retired/deleting).

        Returns:
            List[{employee_id, full_name, sample_count}]
        """
        if not self._initialized:
            self.initialize()

        metas = self.get_all_employee_meta()
        meta_by_emp = {
            normalize_employee_id(str(m.get("employee_id", ""))): m
            for m in metas
            if m.get("employee_id")
        }
        all_points = self._scroll_all()

        employees: Dict[str, Dict] = {}
        for point in all_points:
            payload = point.payload or {}
            raw_eid = payload.get("employee_id")
            if not raw_eid:
                continue
            eid = normalize_employee_id(str(raw_eid))
            meta = meta_by_emp.get(eid)
            gen_id = payload.get("generation_id")

            if meta is not None:
                state = meta.get("lifecycle_state")
                if state == LIFECYCLE_GENERATION_READY:
                    if gen_id != meta.get("active_generation"):
                        continue
                elif state in (LIFECYCLE_LEGACY, LIFECYCLE_MIGRATING, LIFECYCLE_MIGRATION_FAILED):
                    if gen_id is not None:
                        continue
                else:
                    # staging_new, deleting, uncertain (khi chưa có active) -> không liệt kê
                    if not (state == LIFECYCLE_UNCERTAIN and meta.get("active_generation") and gen_id == meta.get("active_generation")):
                        continue
            else:
                # Không có metadata: chỉ liệt kê điểm legacy (chưa có generation_id), bỏ qua orphan
                if gen_id is not None:
                    continue

            if raw_eid not in employees:
                employees[raw_eid] = {
                    "employee_id": raw_eid,
                    "full_name": payload.get("full_name", ""),
                    "sample_count": 0,
                    "model_version": payload.get("model_version", ""),
                }
            employees[raw_eid]["sample_count"] += 1

        return list(employees.values())

    def count(self) -> int:
        """Tổng số vector trong collection."""
        if not self._initialized:
            self.initialize()
        with self._get_client_lock():
            return self._client.count(config.QDRANT_COLLECTION).count

    def collection_info(self) -> Dict[str, Any]:
        """Thông tin collection."""
        if not self._initialized:
            self.initialize()
        with self._get_client_lock():
            info = self._client.get_collection(config.QDRANT_COLLECTION)
        return {
            "name": config.QDRANT_COLLECTION,
            "vector_count": info.vectors_count,
            "points_count": info.points_count,
            "status": str(info.status),
        }

    def close(self) -> None:
        """Đóng kết nối Qdrant client an toàn (đặc biệt quan trọng ở local mode để nhả lock)."""
        with self._get_client_lock():
            if self._client is not None:
                try:
                    self._client.close()
                except Exception as e:
                    logger.warning(f"Lỗi khi đóng Qdrant client: {e}")
                finally:
                    self._client = None
            self._initialized = False
            self._invalidate_snapshot()

    def __repr__(self) -> str:
        status = "connected" if self._initialized else "not connected"
        return (
            f"VectorStore("
            f"host={config.QDRANT_HOST}:{config.QDRANT_PORT}, "
            f"collection={config.QDRANT_COLLECTION}, "
            f"status={status})"
        )
