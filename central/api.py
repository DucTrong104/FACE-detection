"""
API máy chủ trung tâm. Chạy:  uvicorn central.api:app --host 0.0.0.0 --port 8000

Mỗi thiết bị gửi `Authorization: Bearer <device_id>.<secret>` và chỉ gọi được phần có quyền (scope).
"""

import logging
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID

import psycopg
from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg_pool import PoolTimeout
from pydantic import AwareDatetime, BaseModel, Field
from qdrant_client.http.exceptions import ApiException

from central import __version__
from central.service import ApiError, CentralService
from central.settings import Settings

log = logging.getLogger("central")
_bearer = HTTPBearer(auto_error=False)


class RegistrationIn(BaseModel):
    request_id: UUID
    employee_uuid: UUID
    employee_id: str = Field(min_length=1, max_length=64)
    full_name: str = Field(min_length=1, max_length=200)
    base_version: int = Field(ge=0, description="Phiên bản trung tâm mà thiết bị đang có, 0 nếu đăng ký mới")
    generation_id: UUID
    model_version: str = Field(max_length=64)
    embeddings: List[str] = Field(description="Vector float32 little-endian mã hóa base64")


class DisableIn(BaseModel):
    request_id: UUID


class AttendanceBatchIn(BaseModel):
    sent_at: AwareDatetime
    events: List[Dict[str, Any]] = Field(min_length=1, max_length=500)


class AckIn(BaseModel):
    cursor: int = Field(ge=0)
    sent_at: AwareDatetime
    pending_attendance: int = Field(default=0, ge=0)
    pending_registrations: int = Field(default=0, ge=0)
    app_version: str = Field(default="", max_length=64)
    last_error: str = ""


def create_app(settings: Optional[Settings] = None, service: Optional[CentralService] = None) -> FastAPI:
    svc = service or CentralService(settings or Settings())

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        svc.start()
        yield
        svc.stop()

    app = FastAPI(title="Máy chủ chấm công trung tâm", version=__version__, lifespan=lifespan)
    app.state.service = svc

    def error(status: int, code: str, message: str) -> JSONResponse:
        return JSONResponse({"error_code": code, "message": message}, status_code=status)

    @app.exception_handler(ApiError)
    async def _api_error(_req: Request, exc: ApiError):
        return error(exc.status, exc.code, exc.message)

    async def _unavailable(_req: Request, exc: Exception):
        # Lỗi hạ tầng → 503 để thiết bị giữ dữ liệu và thử lại, không coi là bị từ chối
        log.error("Hạ tầng lỗi: %s", exc)
        return error(503, "UNAVAILABLE", "Cơ sở dữ liệu trung tâm tạm thời không sẵn sàng.")

    for exc_type in (psycopg.OperationalError, PoolTimeout, ApiException):
        app.add_exception_handler(exc_type, _unavailable)

    def device(scope: str):
        def _dep(cred: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)) -> str:
            if cred is None:
                raise ApiError(401, "INVALID_TOKEN", "Thiếu token thiết bị.")
            row = svc.authenticate(cred.credentials)
            if scope not in row["scopes"]:
                raise ApiError(403, "SCOPE_REQUIRED", f"Thiết bị không có quyền '{scope}'.")
            return row["device_id"]

        return _dep

    def envelope(**data: Any) -> Dict[str, Any]:
        return {"central_id": svc.central_id, "server_time": datetime.now(timezone.utc).isoformat(), **data}

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    def readyz():
        svc.ready()
        return {"status": "ready"}

    @app.get("/api/v1/info")
    def info(_d: str = Depends(device("pull"))):
        s = svc.settings
        return envelope(model_version=s.model_version, similarity_threshold=s.similarity_threshold)

    @app.post("/api/v1/registrations")
    def register(body: RegistrationIn, device_id: str = Depends(device("enroll"))):
        return svc.register(device_id, body.model_dump())

    @app.post("/api/v1/employees/{employee_uuid}/disable")
    def disable(employee_uuid: UUID, body: DisableIn, device_id: str = Depends(device("manage"))):
        return svc.disable(device_id, str(employee_uuid), str(body.request_id))

    @app.get("/api/v1/employees/{employee_uuid}")
    def employee(employee_uuid: UUID, _d: str = Depends(device("pull"))):
        return svc.employee(str(employee_uuid))

    @app.post("/api/v1/attendance/batch")
    def attendance(body: AttendanceBatchIn, device_id: str = Depends(device("attendance"))):
        return envelope(results=svc.ingest_attendance(device_id, body.sent_at, body.events))

    @app.get("/api/v1/changes")
    def changes(
        cursor: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=500), _d: str = Depends(device("pull"))
    ):
        return envelope(**svc.changes(cursor, limit))

    @app.post("/api/v1/changes/ack")
    def ack(body: AckIn, device_id: str = Depends(device("pull"))):
        return envelope(**svc.ack(device_id, body.cursor, body.model_dump()))

    @app.get("/api/v1/overview")
    def overview(_d: str = Depends(device("monitor"))):
        return envelope(**svc.overview())

    @app.get("/api/v1/sessions")
    def sessions(start: date, end: date, _d: str = Depends(device("monitor"))):
        return envelope(sessions=svc.sessions_between(start.isoformat(), end.isoformat()))

    @app.get("/api/v1/review")
    def review(_d: str = Depends(device("monitor"))):
        return envelope(events=svc.events_needing_review())

    return app


def __getattr__(name: str):
    # Tạo app khi uvicorn cần, để import module trong test không mở kết nối
    if name == "app":
        return create_app()
    raise AttributeError(name)
