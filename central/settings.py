"""Cấu hình máy chủ trung tâm, đọc từ biến môi trường CENTRAL_*."""

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return (os.getenv(name) or "").strip() or default


@dataclass(frozen=True)
class Settings:
    database_url: str = field(
        default_factory=lambda: _env("CENTRAL_DATABASE_URL", "postgresql://central:central@127.0.0.1:5432/central")
    )
    # "memory" chỉ dùng cho kiểm thử
    qdrant_url: str = field(default_factory=lambda: _env("CENTRAL_QDRANT_URL", "http://127.0.0.1:6333"))
    qdrant_api_key: str = field(default_factory=lambda: _env("CENTRAL_QDRANT_API_KEY", ""))
    qdrant_collection: str = field(default_factory=lambda: _env("CENTRAL_QDRANT_COLLECTION", "central_faces"))
    embedding_dim: int = field(default_factory=lambda: int(_env("CENTRAL_EMBEDDING_DIM", "512")))
    # Mọi thiết bị phải dùng cùng model, nếu không vector không so sánh được với nhau
    model_version: str = field(default_factory=lambda: _env("CENTRAL_MODEL_VERSION", "buffalo_l"))
    similarity_threshold: float = field(
        default_factory=lambda: float(_env("CENTRAL_SIMILARITY_THRESHOLD", "0.5"))
    )
    max_shift_hours: float = field(default_factory=lambda: float(_env("CENTRAL_MAX_SHIFT_HOURS", "12")))
    # Lệch giờ quá mức này thì sự kiện bị đánh dấu cần xem lại
    max_clock_skew_seconds: float = field(
        default_factory=lambda: float(_env("CENTRAL_MAX_CLOCK_SKEW_SECONDS", "120"))
    )
