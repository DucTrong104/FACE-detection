"""Typed result wrappers and DTOs for OLPAI application services."""

from dataclasses import dataclass, field
from typing import Any, Generic, Optional, TypeVar

T = TypeVar("T")


@dataclass
class ServiceResult(Generic[T]):
    """Kết quả chuẩn hóa cho mọi lời gọi service (tách biệt dữ liệu và lỗi)."""

    ok: bool
    data: Optional[T] = None
    error_code: Optional[str] = None
    message: str = ""

    @classmethod
    def success(cls, data: Optional[T] = None, message: str = "") -> "ServiceResult[T]":
        return cls(ok=True, data=data, error_code=None, message=message)

    @classmethod
    def failure(
        cls,
        error_code: str,
        message: str,
        data: Optional[T] = None,
    ) -> "ServiceResult[T]":
        return cls(ok=False, data=data, error_code=error_code, message=message)


@dataclass
class EmployeeSummary:
    employee_id: str
    full_name: str
    sample_count: int
    model_version: str = ""


@dataclass
class SystemHealth:
    initialized: bool
    qdrant_ok: bool
    sqlite_ok: bool
    models_ok: bool
    ram_mb: float = 0.0
    camera_owner: Optional[str] = None
    details: dict = field(default_factory=dict)
