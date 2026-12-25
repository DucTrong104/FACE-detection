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

import os
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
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

    def __init__(self):
        self._client = None
        self._initialized = False

    def initialize(self) -> None:
        """
        Kết nối Qdrant theo chế độ cấu hình trong .env:
          - local  : lưu file trên đĩa, không cần Docker  ← mặc định
          - memory : chỉ trong RAM, mất khi tắt           ← test nhanh
          - server : kết nối Docker/server                ← production
        """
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
                # Kết nối server (Docker)
                self._client = QdrantClient(
                    host=config.QDRANT_HOST,
                    port=config.QDRANT_PORT,
                    timeout=10,
                )
                self._client.get_collections()  # test kết nối
                logger.info(
                    f"Qdrant kết nối SERVER tại "
                    f"{config.QDRANT_HOST}:{config.QDRANT_PORT}"
                )

            logger.success(f"Qdrant sẵn sàng (mode={mode})")

            # Tạo collection nếu chưa có
            self._ensure_collection()
            self._initialized = True

        except Exception as e:
            logger.error(f"Không thể khởi tạo Qdrant: {e}")
            if config.QDRANT_MODE == "server":
                logger.info("Server mode: hãy chạy docker run -p 6333:6333 qdrant/qdrant")
            raise

    def _ensure_collection(self) -> None:
        """
        Tạo collection mới nếu chưa tồn tại; nếu đã tồn tại thì kiểm tra cấu hình
        (unnamed vector, kích thước chiều, khoảng cách Cosine và phiên bản model).
        Không bao giờ tự động xóa collection hiện có khi không khớp cấu hình.
        """
        from qdrant_client.models import VectorParams, Distance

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
            return

        info = self._client.get_collection(name)
        self._validate_vector_params(info.config.params.vectors)
        self._validate_model_version()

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
        existing = self.get_employee_points(employee_id)
        count = len(existing)

        if count == 0:
            logger.warning(f"Không tìm thấy vector của nhân viên {employee_id}")
            return 0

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

        logger.info(f"Đã xóa {count} vector của nhân viên {employee_id}")
        return count

    def delete_points(self, point_ids: List[str]) -> None:
        """Xóa một danh sách point theo point_id trong một thao tác batch duy nhất."""
        if not point_ids:
            return
        if not self._initialized:
            self.initialize()

        self._client.delete(
            collection_name=config.QDRANT_COLLECTION,
            points_selector=list(point_ids),
        )
        logger.debug(f"Đã xóa {len(point_ids)} points")

    def delete_point(self, point_id: str) -> None:
        """Xóa một point cụ thể theo point_id."""
        if not self._initialized:
            self.initialize()

        self._client.delete(
            collection_name=config.QDRANT_COLLECTION,
            points_selector=[point_id],
        )
        logger.debug(f"Đã xóa point: {point_id}")

    # ------------------------------------------------------------------
    # TÌM KIẾM
    # ------------------------------------------------------------------

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        query_filter: Optional[Any] = None,
    ) -> List[SearchResult]:
        """
        Tìm kiếm top-k khuôn mặt gần nhất theo cosine similarity.

        Args:
            query_embedding: Vector 512 chiều cần tìm (đã L2-normalize).
            top_k: Số kết quả trả về. Mặc định dùng config.TOP_K.
            score_threshold: Chỉ trả về kết quả có similarity >= ngưỡng này.
                             Mặc định dùng config.SIMILARITY_THRESHOLD.
            query_filter: Bộ lọc Qdrant tùy chọn (Filter).

        Returns:
            Danh sách SearchResult sắp xếp theo similarity giảm dần.
        """
        if not self._initialized:
            self.initialize()

        k = top_k or config.TOP_K
        threshold = score_threshold if score_threshold is not None \
            else config.SIMILARITY_THRESHOLD

        try:
            result = self._client.query_points(
                collection_name=config.QDRANT_COLLECTION,
                query=query_embedding.tolist(),
                query_filter=query_filter,
                limit=k,
                score_threshold=threshold,
                with_payload=True,
            )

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
            logger.error(f"Lỗi khi tìm kiếm: {e}")
            return []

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

    def match_with_status(
        self,
        query_embedding: np.ndarray,
    ) -> Tuple[Optional[SearchResult], str]:
        """
        Tìm kết quả khớp tốt nhất và trả về trạng thái
        ("recognized" | "unknown" | "ambiguous") chỉ với một truy vấn Qdrant.
        """
        threshold = config.SIMILARITY_THRESHOLD
        raw = self.search(query_embedding, top_k=config.TOP_K, score_threshold=0.0)
        results = [r for r in raw if r.similarity >= threshold]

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

        return best, "recognized"

    def find_duplicate_identity(
        self,
        query_embedding: np.ndarray,
        exclude_employee_id: Optional[str] = None,
        score_threshold: Optional[float] = None,
    ) -> Optional[SearchResult]:
        """Kiểm tra embedding có trùng khuôn mặt với nhân viên khác đang có trong Qdrant không."""
        if not self._initialized:
            self.initialize()

        norm_exclude = normalize_employee_id(exclude_employee_id) if exclude_employee_id else None
        threshold = score_threshold if score_threshold is not None else config.SIMILARITY_THRESHOLD

        q_filter = None
        if norm_exclude:
            from qdrant_client.models import FieldCondition, Filter, MatchValue

            q_filter = Filter(
                must_not=[
                    FieldCondition(key="employee_id", match=MatchValue(value=norm_exclude))
                ]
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
    # TRUY VẤN THÔNG TIN
    # ------------------------------------------------------------------

    def get_employee_points(self, employee_id: str) -> List[Dict[str, Any]]:
        """Lấy tất cả point của một nhân viên."""
        if not self._initialized:
            self.initialize()

        from qdrant_client.models import Filter, FieldCondition, MatchValue

        employee_id = normalize_employee_id(employee_id)
        results = self._scroll_all(
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="employee_id",
                        match=MatchValue(value=employee_id),
                    )
                ]
            ),
        )

        return [
            {"point_id": str(r.id), **(r.payload or {})}
            for r in results
        ]

    def employee_exists(self, employee_id: str, include_unnormalized: bool = False) -> bool:
        """Kiểm tra mã nhân viên đã tồn tại trong Qdrant hay chưa."""
        if not self._initialized:
            self.initialize()

        from qdrant_client.models import Filter, FieldCondition, MatchValue

        norm_id = normalize_employee_id(employee_id)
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
        Lấy danh sách nhân viên đã đăng ký (không trùng lặp).

        Returns:
            List[{employee_id, full_name, sample_count}]
        """
        if not self._initialized:
            self.initialize()

        all_points = self._scroll_all()

        # Gom nhóm theo employee_id
        employees: Dict[str, Dict] = {}
        for point in all_points:
            payload = point.payload or {}
            eid = payload.get("employee_id")
            if eid not in employees:
                employees[eid] = {
                    "employee_id": eid,
                    "full_name": payload.get("full_name", ""),
                    "sample_count": 0,
                    "model_version": payload.get("model_version", ""),
                }
            employees[eid]["sample_count"] += 1

        return list(employees.values())

    def count(self) -> int:
        """Tổng số vector trong collection."""
        if not self._initialized:
            self.initialize()
        return self._client.count(config.QDRANT_COLLECTION).count

    def collection_info(self) -> Dict[str, Any]:
        """Thông tin collection."""
        if not self._initialized:
            self.initialize()
        info = self._client.get_collection(config.QDRANT_COLLECTION)
        return {
            "name": config.QDRANT_COLLECTION,
            "vector_count": info.vectors_count,
            "points_count": info.points_count,
            "status": str(info.status),
        }

    def close(self) -> None:
        """Đóng kết nối Qdrant client an toàn (đặc biệt quan trọng ở local mode để nhả lock)."""
        if self._client is not None:
            try:
                self._client.close()
            except Exception as e:
                logger.warning(f"Lỗi khi đóng Qdrant client: {e}")
            finally:
                self._client = None
        self._initialized = False

    def __repr__(self) -> str:
        status = "connected" if self._initialized else "not connected"
        return (
            f"VectorStore("
            f"host={config.QDRANT_HOST}:{config.QDRANT_PORT}, "
            f"collection={config.QDRANT_COLLECTION}, "
            f"status={status})"
        )
