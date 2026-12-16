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

import uuid
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple
import numpy as np
from loguru import logger

from core.config import config


# [ADD] Lỗi riêng cho cấu hình collection không tương thích.
# Lý do: trước đây khi gặp collection "lạ", code tự xóa sạch dữ liệu nhân viên.
# Giờ ta dừng lại và báo lỗi rõ ràng để người dùng tự quyết định (backup, đổi tên...).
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

    # [FIX] Lấy từ config thay vì hard-code 512 → đổi model có số chiều khác
    # chỉ cần sửa .env, và mọi nơi kiểm tra dùng chung một giá trị.
    VECTOR_DIM = config.EMBEDDING_DIM
    DISTANCE = "Cosine"       # metric tìm kiếm

    # [ADD] Kích thước trang khi scroll. Trước đây dùng limit cố định (100/10000)
    # nên khi dữ liệu lớn sẽ âm thầm bỏ sót point (đếm sai số nhân viên/mẫu).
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
        Tạo collection mới nếu chưa tồn tại; nếu đã tồn tại thì KIỂM TRA cấu hình.

        [FIX] Phiên bản cũ gọi delete_collection() ở 2 chỗ:
          - khi collection dùng named vectors
          - trong `except Exception` → bất kỳ lỗi đọc nào (kể cả lỗi mạng
            thoáng qua ở server mode) cũng XÓA SẠCH dữ liệu nhân viên.
        Giờ: KHÔNG BAO GIỜ tự xóa. Kiểm tra đủ 3 điều kiện (unnamed vector,
        size, distance) và model_version; sai thì raise CollectionConfigError
        kèm hướng dẫn xử lý. Lỗi đọc khác được ném lên nguyên vẹn.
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

        # [FIX] Không bọc try/except nuốt lỗi nữa: nếu đọc thất bại thì để lỗi nổi lên,
        # thà không khởi động được còn hơn là xóa nhầm dữ liệu sinh trắc học.
        info = self._client.get_collection(name)
        self._validate_vector_params(info.config.params.vectors)
        self._validate_model_version()

        count = self._client.count(name).count
        logger.info(f"Collection '{name}' đã tồn tại ({count} vectors) — cấu hình hợp lệ")

    def _validate_vector_params(self, vc: Any) -> None:
        """
        [ADD] Kiểm tra cấu hình vector của collection có khớp size/distance không.
        Trước đây chỉ kiểm tra "named vectors" → collection 128 chiều hoặc
        dùng Euclid vẫn được chấp nhận, dẫn đến lỗi khi upsert/search sau này.
        """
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
        """
        [ADD] Kiểm tra vector đã lưu được sinh bởi cùng model với cấu hình hiện tại.
        Lý do: embedding của buffalo_l và buffalo_s cùng 512 chiều nhưng KHÔNG cùng
        không gian → trộn lẫn sẽ cho similarity vô nghĩa mà không hề báo lỗi.
        Chỉ lấy 1 point mẫu (rẻ) vì mọi point đều được kiểm tra khi ghi.
        """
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
        [ADD] Kiểm tra 1 vector trước khi ghi vào Qdrant:
          - đúng số chiều (tránh lỗi khó hiểu từ Qdrant / trộn vector lạ)
          - không chứa NaN/Inf, không phải vector 0 (ảnh hỏng → embedding rác)
          - L2-normalize lại cho chắc chắn để dot product == cosine ở mọi nơi.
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
    ) -> str:
        """
        Lưu một vector embedding của nhân viên vào Qdrant.

        Mỗi nhân viên có thể có nhiều mẫu (sample_index 0, 1, 2...).
        Nhiều mẫu giúp tăng độ chính xác nhận diện ở các góc/ánh sáng khác nhau.

        Args:
            employee_id: Mã nhân viên, ví dụ "EMP001".
            full_name: Tên đầy đủ.
            embedding: Vector 512 chiều đã L2-normalize.
            sample_index: Chỉ số mẫu nếu đăng ký nhiều ảnh cho một người.
            extra_payload: Metadata thêm tùy chọn.

        Returns:
            point_id: UUID của point vừa thêm vào Qdrant.
        """
        if not self._initialized:
            self.initialize()

        from qdrant_client.models import PointStruct

        # [ADD] Kiểm tra số chiều / NaN / chuẩn hóa trước khi ghi (xem _validate_embedding)
        embedding = self._validate_embedding(embedding)

        point_id = str(uuid.uuid4())

        payload = {
            "employee_id": employee_id,
            "full_name": full_name,
            "sample_index": sample_index,
            "model_version": config.INSIGHTFACE_MODEL,
            # [ADD] Lưu kèm số chiều để truy vết/di chuyển dữ liệu khi đổi model
            "embedding_dim": int(embedding.shape[0]),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        if extra_payload:
            # [FIX] Không cho extra_payload ghi đè các trường lõi (employee_id,
            # model_version...) → tránh làm hỏng kiểm tra model_version ở trên.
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
    ) -> List[str]:
        """
        Lưu nhiều mẫu embedding cho một nhân viên cùng lúc.
        Khuyến nghị đăng ký 3–5 mẫu: thẳng mặt, nghiêng trái, nghiêng phải,
        ngước lên, cúi xuống.

        [ADD] start_index: khi THÊM mẫu cho nhân viên đã có, đánh số tiếp theo
        thay vì lặp lại 0,1,2... (trước đây bị trùng sample_index).

        Returns:
            Danh sách point_id đã lưu.
        """
        point_ids = []
        try:
            for i, emb in enumerate(embeddings):
                pid = self.add_embedding(
                    employee_id, full_name, emb, sample_index=start_index + i
                )
                point_ids.append(pid)
        except Exception:
            for pid in point_ids:
                try:
                    self.delete_point(pid)
                except Exception:
                    pass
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

        # Đếm trước khi xóa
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
    ) -> List[SearchResult]:
        """
        Tìm kiếm top-k khuôn mặt gần nhất theo cosine similarity.

        Args:
            query_embedding: Vector 512 chiều cần tìm (đã L2-normalize).
            top_k: Số kết quả trả về. Mặc định dùng config.TOP_K.
            score_threshold: Chỉ trả về kết quả có similarity >= ngưỡng này.
                             Mặc định dùng config.SIMILARITY_THRESHOLD.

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
        [ADD] Tìm kết quả khớp tốt nhất VÀ trả về luôn trạng thái
        ("recognized" | "unknown" | "ambiguous") chỉ với MỘT truy vấn Qdrant.

        Lý do tối ưu: trước đây pipeline gọi find_best_match() (1 query có ngưỡng),
        nếu None lại gọi search() lần 2 không ngưỡng để phân biệt Unknown với
        Ambiguous → mỗi khuôn mặt lạ tốn 2 query/frame. Giờ lấy top-k một lần
        rồi lọc ngưỡng tại chỗ — kết quả giống hệt logic cũ, nhanh hơn.

        Logic (không đổi so với bản cũ):
          1. Lấy các ứng viên vượt ngưỡng SIMILARITY_THRESHOLD.
          2. Không có → unknown.
          3. Nếu người khác đứng ngay sau có gap < AMBIGUITY_GAP → ambiguous.
          4. Ngược lại → recognized.
        """
        threshold = config.SIMILARITY_THRESHOLD
        raw = self.search(query_embedding, top_k=config.TOP_K, score_threshold=0.0)
        results = [r for r in raw if r.similarity >= threshold]

        if not results:
            return None, "unknown"

        best = results[0]

        # Kiểm tra cách biệt: nếu có nhân viên thứ 2 khác người
        # và similarity gần với người đứng đầu → không chắc chắn
        for other in results[1:]:
            if other.employee_id != best.employee_id:
                gap = best.similarity - other.similarity
                # [FIX] 0.05 hard-code → config.AMBIGUITY_GAP (chỉnh được qua .env)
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

    # ------------------------------------------------------------------
    # TRUY VẤN THÔNG TIN
    # ------------------------------------------------------------------

    def get_employee_points(self, employee_id: str) -> List[Dict[str, Any]]:
        """Lấy tất cả point của một nhân viên."""
        if not self._initialized:
            self.initialize()

        from qdrant_client.models import Filter, FieldCondition, MatchValue

        # [FIX] Phân trang qua _scroll_all thay vì limit=100 cố định.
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

    def employee_exists(self, employee_id: str) -> bool:
        """
        [ADD] Kiểm tra nhanh mã nhân viên đã có trong DB chưa.
        Dùng cho kiểm tra trùng ID ở pipeline.register_employee (trước đây chỉ
        có ở 1 chế độ CLI, chế độ batch/pipeline ghi đè âm thầm).
        """
        if not self._initialized:
            self.initialize()

        from qdrant_client.models import Filter, FieldCondition, MatchValue

        points, _ = self._client.scroll(
            collection_name=config.QDRANT_COLLECTION,
            scroll_filter=Filter(
                must=[FieldCondition(key="employee_id", match=MatchValue(value=employee_id))]
            ),
            limit=1,
            with_payload=False,
            with_vectors=False,
        )
        return len(points) > 0

    def _scroll_all(self, scroll_filter: Any = None) -> List[Any]:
        """
        [ADD] Duyệt TOÀN BỘ point bằng phân trang (next_page_offset).
        Thay cho scroll(limit=N) một lần — vốn cắt cụt dữ liệu khi vượt N.
        """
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

        # [FIX] Phân trang thay vì limit=10000 cố định.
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

    def __repr__(self) -> str:
        status = "connected" if self._initialized else "not connected"
        return (
            f"VectorStore("
            f"host={config.QDRANT_HOST}:{config.QDRANT_PORT}, "
            f"collection={config.QDRANT_COLLECTION}, "
            f"status={status})"
        )
