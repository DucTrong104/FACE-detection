"""
Gắn cờ lượt chấm công đáng ngờ và lưu ảnh để quản trị viên xem lại.

  - fake            : điểm người thật thấp liên tục, hoặc bị chặn ở bước chống giả mạo -> gắn cờ ngay
  - repeated_failure: cùng một người thất bại QUÁ `max_failures` lần (quay sai, hết giờ)
  - unknown_face    : khuôn mặt lạ thử QUÁ `max_failures` lượt, mỗi lượt đứng trước camera khoảng 5 giây

Cờ chỉ để người xem lại, không tự khóa ai. Ảnh nằm ở máy này (data/alerts), không đồng bộ lên máy chủ.
"""

import sqlite3
from collections import deque
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from loguru import logger

TZ_VN = timezone(timedelta(hours=7))

FAKE = "fake"
REPEATED_FAILURE = "repeated_failure"
UNKNOWN_FACE = "unknown_face"


@dataclass(frozen=True)
class Suspicion:
    kind: str
    employee_id: Optional[str] = None
    full_name: Optional[str] = None
    failures: int = 0
    real_score: Optional[float] = None


class SuspicionMonitor:
    """Đếm số lần thất bại theo từng người và quyết định lúc nào cần gắn cờ."""

    FAILURE_WINDOW_SEC = 600.0
    # Điểm người thật phải thấp suốt chừng này giây, đủ số khung hình, mới kết luận
    FAKE_HOLD_SEC = 1.5
    FAKE_MIN_SCORES = 8
    # Không gắn cờ giả mạo lại cho cùng một người trong khoảng này
    FAKE_REPEAT_SEC = 60.0
    UNKNOWN_ATTEMPT_SEC = 5.0
    UNKNOWN_GAP_SEC = 2.0

    def __init__(self, max_failures: int = 3, real_score_threshold: float = 0.5):
        self.max_failures = max(0, int(max_failures))
        self.real_score_threshold = float(real_score_threshold)
        self.reset()

    def reset(self) -> None:
        self._failures: Dict[Optional[str], Tuple[int, float]] = {}
        self._last_fake: Dict[str, float] = {}
        self._was_failed = False
        self._scores: Deque[Tuple[float, float]] = deque(maxlen=90)
        self._scored_id: Optional[str] = None
        self._unknown_since: Optional[float] = None
        self._unknown_seen: float = 0.0

    def clear(self, employee_id: Optional[str]) -> None:
        """Chấm công thành công: xóa các lần thất bại trước đó."""
        self._failures.pop(employee_id, None)
        self._scores.clear()

    def _add_failure(self, employee_id: Optional[str], now: float) -> int:
        """Số lần thất bại nếu vừa vượt mức cho phép (rồi đếm lại từ đầu), ngược lại là 0."""
        count, last = self._failures.get(employee_id, (0, now))
        count = 1 if now - last > self.FAILURE_WINDOW_SEC else count + 1
        if count > self.max_failures:
            self._failures.pop(employee_id, None)
            return count
        self._failures[employee_id] = (count, now)
        return 0

    def observe(
        self,
        now: float,
        employee_id: Optional[str] = None,
        full_name: Optional[str] = None,
        failed: bool = False,
        spoof: bool = False,
        real_score: Optional[float] = None,
        unknown: bool = False,
    ) -> Optional[Suspicion]:
        """
        `failed`/`spoof`: lượt xác thực đang báo thất bại / nghi giả mạo.
        `real_score`: chỉ đưa vào khi mặt nhìn thẳng và đủ sáng, lúc đó điểm mới đáng tin.
        """
        just_failed = failed and not self._was_failed
        self._was_failed = failed

        if employee_id is None:
            return self._observe_unknown(now) if unknown else None
        self._unknown_since = None
        self._failures.pop(None, None)

        if self._scored_id != employee_id:
            self._scored_id = employee_id
            self._scores.clear()
        if real_score is not None:
            if self._scores and now - self._scores[-1][0] > 1.0:
                self._scores.clear()
            self._scores.append((now, float(real_score)))

        recent = [s for t, s in self._scores if now - t <= self.FAKE_HOLD_SEC]
        mean = float(np.mean(recent)) if recent else None
        long_enough = bool(self._scores) and now - self._scores[0][0] >= self.FAKE_HOLD_SEC
        looks_fake = (
            long_enough and len(recent) >= self.FAKE_MIN_SCORES and mean < self.real_score_threshold
        )
        if spoof or looks_fake:
            if now - self._last_fake.get(employee_id, float("-inf")) >= self.FAKE_REPEAT_SEC:
                self._last_fake[employee_id] = now
                return Suspicion(FAKE, employee_id, full_name, real_score=mean)

        if just_failed:
            count = self._add_failure(employee_id, now)
            if count:
                return Suspicion(REPEATED_FAILURE, employee_id, full_name, failures=count, real_score=mean)
        return None

    def _observe_unknown(self, now: float) -> Optional[Suspicion]:
        if self._unknown_since is None or now - self._unknown_seen > self.UNKNOWN_GAP_SEC:
            # Có người mới bước vào: không cộng dồn lượt của người trước
            self._unknown_since = now
            self._failures.pop(None, None)
        self._unknown_seen = now
        if now - self._unknown_since < self.UNKNOWN_ATTEMPT_SEC:
            return None
        self._unknown_since = now
        count = self._add_failure(None, now)
        return Suspicion(UNKNOWN_FACE, failures=count) if count else None


class AlertStore:
    """Bảng `attendance_alerts` trong file chấm công, ảnh JPEG trong thư mục `alerts` bên cạnh."""

    MAX_WIDTH = 960

    def __init__(self, db_path: str, keep_days: int = 30):
        self.db_path = str(db_path)
        self.image_dir = Path(db_path).resolve().parent / "alerts"
        self.keep_days = max(1, int(keep_days))
        with closing(self._conn()) as conn, conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS attendance_alerts (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at  TEXT NOT NULL,
                    kind        TEXT NOT NULL,
                    employee_id TEXT,
                    full_name   TEXT,
                    failures    INTEGER NOT NULL DEFAULT 0,
                    real_score  REAL,
                    image_name  TEXT,
                    seen        INTEGER NOT NULL DEFAULT 0
                )
            """)
        self.purge()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, item: Suspicion, frame: Optional[np.ndarray], now: Optional[datetime] = None) -> int:
        when = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        name = self._save_image(frame, item, when)
        with closing(self._conn()) as conn, conn:
            cur = conn.execute(
                "INSERT INTO attendance_alerts (created_at, kind, employee_id, full_name, failures, real_score,"
                " image_name) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (when.isoformat(timespec="seconds"), item.kind, item.employee_id, item.full_name, item.failures,
                 item.real_score, name),
            )
            return int(cur.lastrowid)

    def _save_image(self, frame: Optional[np.ndarray], item: Suspicion, when: datetime) -> Optional[str]:
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            return None
        try:
            h, w = frame.shape[:2]
            if w > self.MAX_WIDTH:
                size = (self.MAX_WIDTH, round(h * self.MAX_WIDTH / w))
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if not ok:
                return None
            self.image_dir.mkdir(parents=True, exist_ok=True)
            name = f"{when.astimezone(TZ_VN):%Y%m%d_%H%M%S_%f}_{item.kind}.jpg"
            (self.image_dir / name).write_bytes(data.tobytes())
            return name
        except (OSError, cv2.error) as exc:
            # Mất ảnh vẫn phải giữ lại cờ
            logger.warning(f"Không lưu được ảnh cảnh báo: {exc}")
            return None

    def list(self, only_unseen: bool = False, limit: int = 300) -> List[Dict[str, Any]]:
        where = "WHERE seen = 0 " if only_unseen else ""
        with closing(self._conn()) as conn:
            rows = conn.execute(
                f"SELECT * FROM attendance_alerts {where}ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["time_vn"] = datetime.fromisoformat(row["created_at"]).astimezone(TZ_VN).strftime("%H:%M %d/%m")
            path = self.image_dir / row["image_name"] if row["image_name"] else None
            item["image_path"] = str(path) if path is not None and path.is_file() else None
            out.append(item)
        return out

    def count_unseen(self) -> int:
        with closing(self._conn()) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM attendance_alerts WHERE seen = 0").fetchone()[0])

    def mark_seen(self, alert_id: int) -> None:
        with closing(self._conn()) as conn, conn:
            conn.execute("UPDATE attendance_alerts SET seen = 1 WHERE id = ?", (int(alert_id),))

    def delete(self, alert_id: int) -> None:
        self._delete_where("id = ?", int(alert_id))

    def purge(self, now: Optional[datetime] = None) -> None:
        """Xóa cờ và ảnh quá hạn lưu."""
        limit = (now or datetime.now(timezone.utc)).astimezone(timezone.utc) - timedelta(days=self.keep_days)
        self._delete_where("created_at < ?", limit.isoformat(timespec="seconds"))

    def _delete_where(self, condition: str, value: Any) -> None:
        with closing(self._conn()) as conn, conn:
            rows = conn.execute(f"SELECT id, image_name FROM attendance_alerts WHERE {condition}", (value,)).fetchall()
            for row in rows:
                if row["image_name"]:
                    try:
                        (self.image_dir / row["image_name"]).unlink(missing_ok=True)
                    except OSError as exc:
                        logger.warning(f"Chưa xóa được ảnh cảnh báo, giữ lại để thử sau: {exc}")
                        continue
                conn.execute("DELETE FROM attendance_alerts WHERE id = ?", (row["id"],))
