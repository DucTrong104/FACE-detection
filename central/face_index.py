"""Chỉ mục khuôn mặt trên Qdrant trung tâm. PostgreSQL là dữ liệu gốc, Qdrant có thể dựng lại."""

import uuid
from typing import Dict, List, NamedTuple, Sequence

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

from central.settings import Settings


class FaceHit(NamedTuple):
    employee_uuid: str
    generation_id: str
    similarity: float


class FaceIndex:
    SEARCH_LIMIT = 50

    def __init__(self, settings: Settings):
        self._collection = settings.qdrant_collection
        self._dim = settings.embedding_dim
        if settings.qdrant_url == "memory":
            self._client = QdrantClient(":memory:")
        else:
            self._client = QdrantClient(
                url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=10
            )

    def ensure_collection(self) -> None:
        if not self._client.collection_exists(self._collection):
            self._client.create_collection(
                self._collection, vectors_config=VectorParams(size=self._dim, distance=Distance.COSINE)
            )

    def ping(self) -> None:
        self._client.get_collection(self._collection)

    def count(self) -> int:
        return self._client.count(self._collection, exact=True).count

    def upsert(self, employee_uuid: str, generation_id: str, vectors: Sequence[np.ndarray]) -> None:
        payload: Dict[str, str] = {"employee_uuid": employee_uuid, "generation_id": generation_id}
        self._client.upsert(
            self._collection,
            points=[
                # ID tất định: ghi lại sau khi rớt mạng không sinh điểm trùng
                PointStruct(
                    id=str(uuid.uuid5(uuid.UUID(generation_id), str(i))), vector=v.tolist(), payload=payload
                )
                for i, v in enumerate(vectors)
            ],
            wait=True,
        )

    def search(self, vector: np.ndarray, threshold: float) -> List[FaceHit]:
        res = self._client.query_points(
            self._collection,
            query=vector.tolist(),
            limit=self.SEARCH_LIMIT,
            score_threshold=threshold,
            with_payload=True,
        )
        return [
            FaceHit(p.payload["employee_uuid"], p.payload["generation_id"], float(p.score)) for p in res.points
        ]

    def delete_generation(self, generation_id: str) -> None:
        self._client.delete(
            self._collection,
            points_selector=Filter(
                must=[FieldCondition(key="generation_id", match=MatchValue(value=generation_id))]
            ),
            wait=True,
        )

    def close(self) -> None:
        self._client.close()
