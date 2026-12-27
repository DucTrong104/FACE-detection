"""HTTP client gọi máy chủ trung tâm."""

import base64
from datetime import datetime, timezone
from typing import Any, Dict, List
from urllib.parse import urlsplit

import numpy as np
import requests


class SyncError(Exception):
    """Lỗi khi nói chuyện với máy chủ trung tâm."""


class SyncUnavailable(SyncError):
    """Mất mạng hoặc máy chủ tạm lỗi: giữ dữ liệu và thử lại sau."""


class SyncConfigError(SyncError):
    """Sai token, sai chứng chỉ, sai model...: cần người sửa, thử lại cũng vô ích."""


class SyncRejected(SyncError):
    """Máy chủ từ chối riêng yêu cầu này."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class CentralClient:
    def __init__(
        self, base_url: str, token: str, ca_file: str = "", allow_insecure_http: bool = False,
        timeout: float = 15.0,
    ):
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise SyncConfigError("SYNC_SERVER_URL không hợp lệ, ví dụ đúng: https://192.168.1.10:8443")
        if not token:
            raise SyncConfigError("Thiếu SYNC_DEVICE_TOKEN.")
        if (
            parts.scheme == "http"
            and parts.hostname not in ("127.0.0.1", "localhost", "::1")
            and not allow_insecure_http
        ):
            raise SyncConfigError("Từ chối gửi dữ liệu khuôn mặt qua HTTP không mã hóa. Hãy dùng https://")
        self._base = base_url.rstrip("/")
        self._timeout = (min(5.0, timeout), timeout)
        self._http = requests.Session()
        self._http.headers["Authorization"] = f"Bearer {token}"
        self._verify: Any = ca_file or True

    def _call(self, method: str, path: str, **kwargs: Any) -> Dict[str, Any]:
        try:
            # Truyền verify theo từng lần gọi: biến môi trường REQUESTS_CA_BUNDLE được ưu tiên hơn Session.verify
            resp = self._http.request(
                method, self._base + path, timeout=self._timeout, verify=self._verify, allow_redirects=False, **kwargs
            )
        except requests.exceptions.SSLError as exc:
            raise SyncConfigError(f"Chứng chỉ HTTPS không hợp lệ, kiểm tra SYNC_CA_FILE: {exc}") from exc
        except OSError as exc:  # gồm requests.RequestException và lỗi không đọc được file CA
            if self._verify is not True and "TLS CA certificate" in str(exc):
                raise SyncConfigError(f"Không đọc được SYNC_CA_FILE: {self._verify}") from exc
            raise SyncUnavailable(f"Không kết nối được máy chủ: {type(exc).__name__}") from exc
        try:
            data = resp.json()
        except ValueError:
            data = None
        if resp.status_code == 200 and isinstance(data, dict):
            return data
        body = data if isinstance(data, dict) else {}
        code = str(body.get("error_code") or f"HTTP_{resp.status_code}")
        message = str(body.get("message") or body.get("detail") or code)
        if resp.status_code == 401:
            raise SyncConfigError(message)
        # Chỉ coi là từ chối khi đúng máy chủ của ta trả lời; proxy hay trang lỗi lạ thì thử lại
        if 400 <= resp.status_code < 500 and resp.status_code not in (408, 429) and (
            body.get("error_code") or resp.status_code == 422
        ):
            raise SyncRejected(code, message)
        raise SyncUnavailable(f"Máy chủ trả lỗi {resp.status_code}: {message}")

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def info(self) -> Dict[str, Any]:
        return self._call("GET", "/api/v1/info")

    def register(self, embeddings: List[np.ndarray], **fields: Any) -> Dict[str, Any]:
        encoded = [base64.b64encode(np.asarray(e, dtype="<f4").tobytes()).decode() for e in embeddings]
        return self._call("POST", "/api/v1/registrations", json={**fields, "embeddings": encoded})

    def disable(self, employee_uuid: str, request_id: str) -> Dict[str, Any]:
        return self._call("POST", f"/api/v1/employees/{employee_uuid}/disable", json={"request_id": request_id})

    def employee(self, employee_uuid: str) -> Dict[str, Any]:
        return self._call("GET", f"/api/v1/employees/{employee_uuid}")

    def upload_attendance(self, events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        body = {"sent_at": self._now(), "events": events}
        return self._call("POST", "/api/v1/attendance/batch", json=body)["results"]

    def changes(self, cursor: int, limit: int = 100) -> Dict[str, Any]:
        return self._call("GET", "/api/v1/changes", params={"cursor": cursor, "limit": limit})

    def ack(self, cursor: int, **status: Any) -> Dict[str, Any]:
        return self._call("POST", "/api/v1/changes/ack", json={"cursor": cursor, "sent_at": self._now(), **status})

    def overview(self) -> Dict[str, Any]:
        return self._call("GET", "/api/v1/overview")

    def close(self) -> None:
        self._http.close()


def decode_embeddings(items: List[str]) -> List[np.ndarray]:
    return [np.frombuffer(base64.b64decode(i), dtype="<f4").astype(np.float32) for i in items]
