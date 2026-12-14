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
from typing import List, Optional, Dict, Any
import numpy as np
from loguru import logger

from core.config import config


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

    VECTOR_DIM = 512          # chiều embedding ArcFace
    DISTANCE = "Cosine"       # metric tìm kiếm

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
        Tạo collection mới nếu chưa tồn tại.
        Nếu collection cũ bị lỗi cấu hình vector, xóa và tạo lại.
        """
        from qdrant_client.models import VectorParams, Distance

        collections = [
            c.name for c in self._client.get_collections().collections
        ]

        if config.QDRANT_COLLECTION in collections:
            # Kiểm tra collection hiện tại có cấu hình vector đúng không
            try:
                info = self._client.get_collection(config.QDRANT_COLLECTION)
                # Nếu collection dùng named vectors (dict) thay vì unnamed → xóa và tạo lại
                vc = info.config.params.vectors
                if isinstance(vc, dict):
                    logger.warning(
                        f"Collection '{config.QDRANT_COLLECTION}' dùng named vectors, "
                        f"xóa và tạo lại với unnamed vectors..."
                    )
                    self._client.delete_collection(config.QDRANT_COLLECTION)
                    collections = []  # trigger tạo mới bên dưới
                else:
                    count = self._client.count(config.QDRANT_COLLECTION).count
                    logger.info(
                        f"Collection '{config.QDRANT_COLLECTION}' đã tồn tại "
                        f"({count} vectors)"
                    )
                    return
            except Exception:
                # Không đọc được config → xóa và tạo lại cho an toàn
                self._client.delete_collection(config.QDRANT_COLLECTION)
                collections = []

        # Tạo collection mới với unnamed vector (size=512, cosine)
        self._client.create_collection(
            collection_name=config.QDRANT_COLLECTION,
            vectors_config=VectorParams(
                size=self.VECTOR_DIM,
                distance=Distance.COSINE,
            ),
        )
        logger.info(f"Đã tạo collection: '{config.QDRANT_COLLECTION}'")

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

        point_id = str(uuid.uuid4())

        payload = {
            "employee_id": employee_id,
            "full_name": full_name,
            "sample_index": sample_index,
            "model_version": config.INSIGHTFACE_MODEL,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        if extra_payload:
            payload.update(extra_payload)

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
    ) -> List[str]:
        """
        Lưu nhiều mẫu embedding cho một nhân viên cùng lúc.
        Khuyến nghị đăng ký 3–5 mẫu: thẳng mặt, nghiêng trái, nghiêng phải,
        ngước lên, cúi xuống.

        Returns:
            Danh sách point_id đã lưu.
        """
        point_ids = []
        try:
            for i, emb in enumerate(embeddings):
                pid = self.add_embedding(employee_id, full_name, emb, sample_index=i)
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
        Trả về kết quả khớp tốt nhất duy nhất.

        Logic:
          1. Tìm top-k kết quả vượt ngưỡng.
          2. Nếu không có → Unknown.
          3. Nếu có nhiều nhân viên khác nhau trong top-k,
             kiểm tra xem nhân viên đứng đầu có cách biệt rõ ràng không.
             Nếu hai nhân viên có similarity quá gần nhau → từ chối (Unknown)
             để tránh nhầm lẫn.
          4. Trả về nhân viên có similarity cao nhất.
        """
        results = self.search(query_embedding, top_k=config.TOP_K)

        if not results:
            return None

        best = results[0]

        # Kiểm tra cách biệt: nếu có nhân viên thứ 2 khác người
        # và similarity gần với người đứng đầu → không chắc chắn
        for other in results[1:]:
            if other.employee_id != best.employee_id:
                gap = best.similarity - other.similarity
                if gap < 0.05:  # cách biệt dưới 5% → không đủ tin cậy
                    logger.warning(
                        f"Kết quả không rõ ràng: "
                        f"{best.employee_id}({best.similarity:.3f}) vs "
                        f"{other.employee_id}({other.similarity:.3f}), "
                        f"gap={gap:.3f}"
                    )
                    return None
                break

        return best

    # ------------------------------------------------------------------
    # TRUY VẤN THÔNG TIN
    # ------------------------------------------------------------------

    def get_employee_points(self, employee_id: str) -> List[Dict[str, Any]]:
        """Lấy tất cả point của một nhân viên."""
        if not self._initialized:
            self.initialize()

        from qdrant_client.models import Filter, FieldCondition, MatchValue

        results, _ = self._client.scroll(
            collection_name=config.QDRANT_COLLECTION,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="employee_id",
                        match=MatchValue(value=employee_id),
                    )
                ]
            ),
            with_payload=True,
            with_vectors=False,
            limit=100,
        )

        return [
            {"point_id": str(r.id), **r.payload}
            for r in results
        ]

    def get_all_employees(self) -> List[Dict[str, str]]:
        """
        Lấy danh sách nhân viên đã đăng ký (không trùng lặp).

        Returns:
            List[{employee_id, full_name, sample_count}]
        """
        if not self._initialized:
            self.initialize()

        all_points, _ = self._client.scroll(
            collection_name=config.QDRANT_COLLECTION,
            with_payload=True,
            with_vectors=False,
            limit=10000,
        )

        # Gom nhóm theo employee_id
        employees: Dict[str, Dict] = {}
        for point in all_points:
            eid = point.payload.get("employee_id")
            if eid not in employees:
                employees[eid] = {
                    "employee_id": eid,
                    "full_name": point.payload.get("full_name", ""),
                    "sample_count": 0,
                    "model_version": point.payload.get("model_version", ""),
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
