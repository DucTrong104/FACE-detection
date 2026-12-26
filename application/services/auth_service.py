"""Xác thực mật khẩu quản trị cho khu vực Admin (băm scrypt + muối, khóa tạm khi sai nhiều lần)."""

import hashlib
import hmac
import json
import os
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from loguru import logger

from application.services.models import ServiceResult
from core.config import config

MIN_PASSWORD_LENGTH = 6
_SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1, "dklen": 32}


class AdminAuthService:
    """Lưu và kiểm tra mật khẩu Admin; file chỉ chứa muối + mã băm, không chứa mật khẩu."""

    def __init__(
        self,
        path: Optional[Path] = None,
        max_failures: int = 5,
        lock_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._path = Path(path) if path is not None else Path(config.CONFIG_DIR) / "admin_auth.json"
        self._max_failures = max(1, int(max_failures))
        self._lock_seconds = float(lock_seconds)
        self._clock = clock
        self._mutex = threading.Lock()
        self._failures = 0
        self._locked_until = 0.0

    @property
    def is_configured(self) -> bool:
        # File hỏng vẫn tính là đã cấu hình: không cho người đứng ở kiosk tự đặt mật khẩu mới.
        return self._path.exists()

    @staticmethod
    def _hash(password: str, salt: bytes) -> bytes:
        return hashlib.scrypt(password.encode("utf-8"), salt=salt, **_SCRYPT)

    def set_initial_password(self, password: str) -> ServiceResult[None]:
        """Đặt mật khẩu lần đầu; từ chối nếu đã có mật khẩu."""
        if self.is_configured:
            return ServiceResult.failure("ALREADY_CONFIGURED", "Mật khẩu quản trị đã được đặt.")
        if len(password or "") < MIN_PASSWORD_LENGTH:
            return ServiceResult.failure(
                "WEAK_PASSWORD", f"Mật khẩu cần ít nhất {MIN_PASSWORD_LENGTH} ký tự."
            )
        salt = os.urandom(16)
        payload = {"salt": salt.hex(), "hash": self._hash(password, salt).hex()}
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, self._path)
        except OSError as exc:
            return ServiceResult.failure("WRITE_FAILED", f"Không lưu được mật khẩu: {exc}")
        logger.info("Đã đặt mật khẩu quản trị lần đầu.")
        return ServiceResult.success(message="Đã đặt mật khẩu quản trị.")

    def verify(self, password: str) -> ServiceResult[None]:
        with self._mutex:
            wait = self._locked_until - self._clock()
            if wait > 0:
                return ServiceResult.failure("LOCKED", f"Sai quá nhiều lần. Thử lại sau {int(wait) + 1} giây.")
            try:
                data = json.loads(self._path.read_text(encoding="utf-8"))
                salt, expected = bytes.fromhex(data["salt"]), bytes.fromhex(data["hash"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                logger.error(f"Không đọc được file mật khẩu quản trị: {exc}")
                return ServiceResult.failure(
                    "AUTH_FILE_ERROR", f"Không đọc được file mật khẩu: {self._path}"
                )
            if hmac.compare_digest(self._hash(password or "", salt), expected):
                self._failures = 0
                logger.info("Đăng nhập quản trị thành công.")
                return ServiceResult.success(message="Đăng nhập thành công.")

            self._failures += 1
            logger.warning(f"Đăng nhập quản trị sai ({self._failures}/{self._max_failures}).")
            if self._failures >= self._max_failures:
                self._failures = 0
                self._locked_until = self._clock() + self._lock_seconds
                return ServiceResult.failure(
                    "LOCKED", f"Sai quá nhiều lần. Thử lại sau {int(self._lock_seconds)} giây."
                )
            return ServiceResult.failure("WRONG_PASSWORD", "Mật khẩu không đúng.")
