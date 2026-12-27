"""
Module quản lý chấm công — SQLite, múi giờ GMT+7.

Schema:
  attendance (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id   TEXT NOT NULL,
    full_name     TEXT NOT NULL,
    check_in      TEXT,          -- ISO8601 UTC, hiển thị GMT+7
    check_out     TEXT,          -- ISO8601 UTC, hiển thị GMT+7
    work_seconds  INTEGER,       -- tổng giây làm việc
    date          TEXT,          -- YYYY-MM-DD theo GMT+7
    note          TEXT
  )

Quy tắc:
  - Mỗi ngày (GMT+7) mỗi nhân viên chỉ có 1 bản ghi.
  - Lần nhận diện đầu trong ngày → CHECK_IN.
  - Lần tiếp theo (cách lần trước ≥ 60 giây) → CHECK_OUT, tính giờ.
  - CHECK_OUT có thể bị ghi đè nhiều lần (lấy lần cuối cùng).
  - Chống spam: không ghi nhận nếu < MIN_INTERVAL_SEC giây kể từ lần trước.
"""

import csv
import math
import sqlite3
import os
import unicodedata
import uuid
from contextlib import closing, contextmanager
from datetime import datetime, timezone, timedelta
from typing import Optional, List, Dict, Any
from loguru import logger

from core.config import config

# GMT+7
TZ_VN = timezone(timedelta(hours=7))

# Thời gian tối thiểu giữa 2 lần chấm công thành công (mặc định 5 phút)
COOLDOWN_SEC = config.ATTENDANCE_COOLDOWN_SEC
MIN_INTERVAL_SEC = COOLDOWN_SEC

# Giới hạn tối đa cho một ca làm việc qua đêm; quá mức này là quên check-out
OVERNIGHT_SHIFT_MAX_SEC = int(config.MAX_SHIFT_HOURS * 3600)

# Đường dẫn mặc định (quản lý tập trung qua config.SQLITE_DB_PATH)
_DEFAULT_DB = config.SQLITE_DB_PATH


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _to_vn(dt: datetime) -> datetime:
    """Chuyển datetime UTC → GMT+7."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(TZ_VN)


def _today_vn() -> str:
    """Ngày hôm nay theo GMT+7, dạng YYYY-MM-DD."""
    return _to_vn(_now_utc()).strftime("%Y-%m-%d")


def _parse_db_time(time_str: str, date_str: str) -> datetime:
    """Parse chuỗi giờ từ DB (hỗ trợ cả HH:MM:SS GMT+7 lẫn ISO8601 cũ) → datetime GMT+7."""
    if "T" in time_str:
        dt = datetime.fromisoformat(time_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return _to_vn(dt)
    return datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ_VN)


def _fold_vn(text: str) -> str:
    """Bỏ dấu tiếng Việt và viết thường: 'Đức' → 'duc'."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c)).replace("đ", "d")


def _vn_contains(text: Optional[str], keyword: str) -> int:
    """
    So khớp chuỗi con không phân biệt hoa/thường cho tiếng Việt (LOWER của SQLite chỉ xử lý ASCII).
    Từ khóa không dấu khớp cả chữ có dấu; từ khóa có dấu phải khớp đúng dấu.
    """
    if not text:
        return 0
    kw = unicodedata.normalize("NFC", keyword).lower()
    if kw in unicodedata.normalize("NFC", text).lower():
        return 1
    return int(_fold_vn(kw) == kw and kw in _fold_vn(text))


def _fmt_duration(seconds: int) -> str:
    """Định dạng số giây thành HH:MM:SS."""
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def _resolve_last_event_time(row: sqlite3.Row, fallback_date: str) -> Optional[datetime]:
    """Xác định mốc thời gian GMT+7 của sự kiện gần nhất trên bản ghi (hỗ trợ cả ca qua đêm)."""
    row_date = row["date"] or fallback_date
    co_val = row["check_out"]
    ci_val = row["check_in"]
    if co_val and co_val != "unknown":
        co_dt = _parse_db_time(co_val, row_date)
        if "T" not in co_val and ci_val and "T" not in ci_val:
            ci_dt = _parse_db_time(ci_val, row_date)
            if co_dt < ci_dt:
                co_dt = co_dt + timedelta(days=1)
        return co_dt
    if ci_val:
        return _parse_db_time(ci_val, row_date)
    return None


class AttendanceDB:
    """Quản lý toàn bộ thao tác chấm công với SQLite."""

    # Trạng thái đồng bộ của một dòng chấm công (cột sync_status)
    #   NULL: chỉ có ở máy này · pending: chờ gửi · synced: khớp máy chủ · rejected: máy chủ từ chối
    def __init__(self, db_path: str = _DEFAULT_DB, sync_enabled: Optional[bool] = None):
        self.sync_enabled = config.SYNC_ENABLED if sync_enabled is None else bool(sync_enabled)
        self.db_path = os.path.abspath(db_path)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    # ------------------------------------------------------------------
    # Khởi tạo
    # ------------------------------------------------------------------

    def _init_db(self):
        """Tạo bảng nếu chưa tồn tại, bật WAL mode một lần và nâng cấp index an toàn."""
        # Bật WAL mode ở cấp DB header (chỉ cần cấu hình một lần lúc khởi tạo, ngoài transaction ghi)
        with closing(self._conn()) as conn:
            conn.execute("PRAGMA journal_mode=WAL")

        with self._transaction() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS attendance (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    employee_id  TEXT    NOT NULL,
                    full_name    TEXT    NOT NULL,
                    check_in     TEXT,
                    check_out    TEXT,
                    work_seconds INTEGER DEFAULT 0,
                    date         TEXT    NOT NULL,
                    note         TEXT    DEFAULT ''
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_emp_date "
                "ON attendance(employee_id, date)"
            )
            self._init_sync_schema(conn)
            # Gỡ bỏ unique index cũ (1 dòng/ngày) để hỗ trợ nhiều phiên/ngày mà không mất dữ liệu cũ
            conn.execute("DROP INDEX IF EXISTS idx_unique_emp_date")
            # Chỉ đảm bảo không có 2 phiên đang mở cùng lúc cho cùng 1 nhân viên (nếu dữ liệu cũ hợp lệ)
            dup_open = conn.execute(
                "SELECT 1 FROM attendance "
                "WHERE check_out IS NULL OR check_out = 'unknown' "
                "GROUP BY employee_id HAVING COUNT(*) > 1 LIMIT 1"
            ).fetchone()
            if dup_open is None:
                conn.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS idx_one_open_session_per_emp "
                    "ON attendance(employee_id) "
                    "WHERE check_out IS NULL OR check_out = 'unknown'"
                )
        logger.debug(f"AttendanceDB sẵn sàng: {self.db_path}")

    @staticmethod
    def _init_sync_schema(conn: sqlite3.Connection) -> None:
        """Cột và bảng phục vụ đồng bộ. Chỉ thêm, không sửa dữ liệu cũ."""
        columns = {r["name"] for r in conn.execute("PRAGMA table_info(attendance)")}
        for name in ("session_uid", "employee_uuid", "sync_status"):
            if name not in columns:
                conn.execute(f"ALTER TABLE attendance ADD COLUMN {name} TEXT")
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_attendance_session_uid ON attendance(session_uid)")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS attendance_outbox (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id      TEXT NOT NULL UNIQUE,
                session_uid   TEXT NOT NULL,
                employee_id   TEXT NOT NULL,
                employee_uuid TEXT,
                event_type    TEXT NOT NULL,
                occurred_at   TEXT NOT NULL,
                status        TEXT NOT NULL DEFAULT 'pending',
                reason        TEXT NOT NULL DEFAULT ''
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sync_employees (
                employee_uuid   TEXT PRIMARY KEY,
                employee_id     TEXT NOT NULL,
                full_name       TEXT NOT NULL,
                status          TEXT NOT NULL,
                generation_id   TEXT,
                central_version INTEGER NOT NULL DEFAULT 0,
                reason          TEXT NOT NULL DEFAULT '',
                updated_at      TEXT NOT NULL
            )
        """)
        conn.execute("CREATE TABLE IF NOT EXISTS sync_state (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

    @staticmethod
    def _enqueue_event(conn, event_id, session_uid, employee_id, employee_uuid, event_type, occurred_at) -> None:
        conn.execute(
            "INSERT OR IGNORE INTO attendance_outbox "
            "(event_id, session_uid, employee_id, employee_uuid, event_type, occurred_at) VALUES (?, ?, ?, ?, ?, ?)",
            (event_id, session_uid, employee_id, employee_uuid, event_type,
             occurred_at.astimezone(timezone.utc).isoformat()),
        )

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.create_function("vn_contains", 2, _vn_contains, deterministic=True)
        return conn

    @contextmanager
    def _transaction(self):
        """Quản lý transaction SQLite an toàn (BEGIN IMMEDIATE, rollback khi lỗi, luôn đóng kết nối)."""
        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Logic chấm công chính
    # ------------------------------------------------------------------

    def check_in(self, employee_id: str, full_name: str) -> Dict[str, Any]:
        """Thực hiện CHECK_IN tường minh, từ chối nếu đã check-in hôm nay."""
        return self.record(employee_id, full_name, action_mode="check_in")

    def check_out(self, employee_id: str, full_name: str) -> Dict[str, Any]:
        """Thực hiện CHECK_OUT tường minh, từ chối nếu chưa có CHECK_IN hợp lệ."""
        return self.record(employee_id, full_name, action_mode="check_out")

    @staticmethod
    def _find_open_session(conn, employee_id: str, now_vn: datetime, today_vn: str) -> Optional[sqlite3.Row]:
        """Phiên chưa ra còn hiệu lực: của hôm nay, hoặc ca qua đêm chưa quá MAX_SHIFT_HOURS."""
        row = conn.execute(
            "SELECT * FROM attendance "
            "WHERE employee_id=? AND (check_out IS NULL OR check_out='unknown') "
            "ORDER BY id DESC LIMIT 1",
            (employee_id,)
        ).fetchone()
        if row is None:
            return None
        row_date = row["date"] or today_vn
        if row_date == today_vn:
            return row
        if row["check_in"]:
            open_age = (now_vn - _parse_db_time(row["check_in"], row_date)).total_seconds()
            if 0 <= open_age <= OVERNIGHT_SHIFT_MAX_SEC:
                return row
        return None

    def next_action(self, employee_id: str) -> str:
        """Lượt chấm công tiếp theo của nhân viên: "check_out" nếu đang có phiên mở, ngược lại "check_in"."""
        with closing(self._conn()) as conn:
            open_row = self._find_open_session(conn, employee_id, _to_vn(_now_utc()), _today_vn())
        return "check_in" if open_row is None else "check_out"

    def record(
        self,
        employee_id: str,
        full_name: str,
        action_mode: str = "auto",
        employee_uuid: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Ghi nhận một lần nhận diện thành công với SQLite transaction an toàn.

        Args:
            employee_id: Mã nhân viên.
            full_name: Họ tên nhân viên.
            action_mode: "auto" (mặc định), "check_in", hoặc "check_out".
            employee_uuid: Định danh dùng khi đồng bộ (có thể bỏ trống, bộ đồng bộ sẽ tự tra).

        Khi bật đồng bộ, sự kiện được ghi vào attendance_outbox trong CÙNG transaction,
        nên không bao giờ có chấm công đã lưu mà quên gửi, hoặc ngược lại.

        Returns dict với các key:
          action        : "check_in" | "check_out" | "ignored" | "rejected" | "error"
          message       : Chuỗi hiển thị lên màn hình
          check_in_vn   : Giờ vào (chuỗi HH:MM:SS GMT+7) hoặc None
          check_out_vn  : Giờ ra (chuỗi HH:MM:SS GMT+7) hoặc None
          work_duration : Chuỗi HH:MM:SS hoặc None
          work_seconds  : int
        """
        now_utc  = _now_utc()
        today_vn = _today_vn()
        now_vn   = _to_vn(now_utc)

        try:
            logger.debug(f"DB write attempt | emp={employee_id} | mode={action_mode} | date={today_vn}")
            with self._transaction() as conn:
                open_row = self._find_open_session(conn, employee_id, now_vn, today_vn)

                latest_row = conn.execute(
                    # Theo giờ thay vì id: phiên từ máy khác có thể được thêm vào muộn hơn
                    "SELECT * FROM attendance WHERE employee_id=? ORDER BY date DESC, check_in DESC, id DESC LIMIT 1",
                    (employee_id,)
                ).fetchone()

                effective_mode = action_mode
                if effective_mode == "auto":
                    effective_mode = "check_out" if open_row is not None else "check_in"

                # ── CHECK_IN ────────────────────────────────────────────
                if effective_mode == "check_in":
                    if open_row is not None:
                        ci_vn = _parse_db_time(open_row["check_in"], open_row["date"] or today_vn)
                        return {
                            "action"       : "rejected",
                            "message"      : "Bạn chưa checkout phiên làm việc trước",
                            "date"         : open_row["date"] or today_vn,
                            "check_in_vn"  : ci_vn.strftime("%H:%M:%S"),
                            "check_out_vn" : None,
                            "work_duration": None,
                            "work_seconds" : 0,
                        }

                    if latest_row is not None:
                        last_dt = _resolve_last_event_time(latest_row, today_vn)
                        if last_dt is not None:
                            elapsed = (now_vn - last_dt).total_seconds()
                            if 0 <= elapsed < COOLDOWN_SEC:
                                rem_total = max(1, int(math.ceil(COOLDOWN_SEC - elapsed)))
                                rem_m, rem_s = divmod(rem_total, 60)
                                return {
                                    "action"       : "rejected",
                                    "message"      : f"Vui lòng chờ {rem_m} phút {rem_s:02d} giây rồi chấm công vào",
                                    "date"         : today_vn,
                                    "check_in_vn"  : None,
                                    "check_out_vn" : None,
                                    "work_duration": None,
                                    "work_seconds" : 0,
                                }

                    stale_rows = conn.execute(
                        "SELECT id, date FROM attendance "
                        "WHERE employee_id=? AND date!=? AND (check_out IS NULL OR check_out='unknown')",
                        (employee_id, today_vn)
                    ).fetchall()
                    if stale_rows:
                        stale_dates = ", ".join(r["date"] for r in stale_rows)
                        conn.execute(
                            "UPDATE attendance "
                            "SET check_out='23:59:59', work_seconds=0, "
                            "    note=CASE WHEN note IS NULL OR note='' "
                            "         THEN 'Tự động đóng do quên check-out ngày trước' "
                            "         ELSE note || ' | Tự động đóng do quên check-out ngày trước' END "
                            "WHERE employee_id=? AND date!=? AND (check_out IS NULL OR check_out='unknown')",
                            (employee_id, today_vn)
                        )
                        logger.warning(
                            f"Tự động đóng {len(stale_rows)} phiên chưa check-out từ ngày trước "
                            f"cho {employee_id} (ngày: {stale_dates})"
                        )

                    ci_str = now_vn.strftime("%H:%M:%S")
                    session_uid = str(uuid.uuid4())
                    conn.execute(
                        "INSERT INTO attendance (employee_id, full_name, check_in, check_out, date, "
                        "session_uid, employee_uuid, sync_status) VALUES (?, ?, ?, 'unknown', ?, ?, ?, ?)",
                        (employee_id, full_name, ci_str, today_vn, session_uid, employee_uuid,
                         "pending" if self.sync_enabled else None)
                    )
                    if self.sync_enabled:
                        self._enqueue_event(
                            conn, session_uid, session_uid, employee_id, employee_uuid, "check_in", now_utc
                        )
                    logger.info(f"CHECK_IN  {full_name} ({employee_id}) lúc {ci_str}")
                    msg = f"Vào làm: {ci_str}"
                    if stale_rows:
                        msg += " (đã đóng phiên quên check-out ngày trước)"
                    return {
                        "action"       : "check_in",
                        "message"      : msg,
                        "date"         : today_vn,
                        "check_in_vn"  : ci_str,
                        "check_out_vn" : None,
                        "work_duration": None,
                        "work_seconds" : 0,
                    }

                # ── CHECK_OUT ───────────────────────────────────────────
                if open_row is None or not open_row["check_in"]:
                    return {
                        "action"       : "rejected",
                        "message"      : "Bạn chưa checkin phiên làm việc",
                        "date"         : today_vn,
                        "check_in_vn"  : None,
                        "check_out_vn" : None,
                        "work_duration": None,
                        "work_seconds" : 0,
                    }

                ci_vn = _parse_db_time(open_row["check_in"], open_row["date"] or today_vn)
                elapsed = (now_vn - ci_vn).total_seconds()
                if elapsed < COOLDOWN_SEC:
                    rem_total = max(1, int(math.ceil(COOLDOWN_SEC - elapsed)))
                    rem_m, rem_s = divmod(rem_total, 60)
                    return {
                        "action"       : "rejected",
                        "message"      : f"Vui lòng chờ {rem_m} phút {rem_s:02d} giây rồi chấm công ra",
                        "date"         : today_vn,
                        "check_in_vn"  : ci_vn.strftime("%H:%M:%S"),
                        "check_out_vn" : None,
                        "work_duration": None,
                        "work_seconds" : 0,
                    }

                work_sec = max(0, int(elapsed))
                duration = _fmt_duration(work_sec)
                co_str   = now_vn.strftime("%H:%M:%S")
                shift_date = open_row["date"] or today_vn
                is_overnight = shift_date != today_vn

                if is_overnight:
                    overnight_note = f"Ca qua đêm (ra ngày {today_vn})"
                    conn.execute(
                        "UPDATE attendance "
                        "SET check_out=?, work_seconds=?, "
                        "    note=CASE WHEN note IS NULL OR note='' THEN ? "
                        "         ELSE note || ' | ' || ? END "
                        "WHERE id=?",
                        (co_str, work_sec, overnight_note, overnight_note, open_row["id"])
                    )
                else:
                    conn.execute(
                        "UPDATE attendance SET check_out=?, work_seconds=? WHERE id=?",
                        (co_str, work_sec, open_row["id"])
                    )
                if self.sync_enabled:
                    session_uid = open_row["session_uid"] or str(uuid.uuid4())
                    emp_uuid = employee_uuid or open_row["employee_uuid"]
                    if open_row["sync_status"] is None:
                        # Check-in từ trước khi bật đồng bộ: gửi kèm để phiên có đủ hai đầu
                        self._enqueue_event(conn, session_uid, session_uid, employee_id, emp_uuid, "check_in", ci_vn)
                    self._enqueue_event(
                        conn, str(uuid.uuid4()), session_uid, employee_id, emp_uuid, "check_out", now_utc
                    )
                    conn.execute(
                        "UPDATE attendance SET session_uid=?, employee_uuid=?, sync_status='pending' WHERE id=?",
                        (session_uid, emp_uuid, open_row["id"])
                    )
                logger.info(
                    f"CHECK_OUT {full_name} ({employee_id}) | "
                    f"Ra: {co_str} | "
                    f"Làm: {duration}"
                )
                return {
                    "action"       : "check_out",
                    "message"      : f"Ra về: {co_str}  Làm: {duration}",
                    "date"         : shift_date,
                    "check_in_vn"  : ci_vn.strftime("%H:%M:%S"),
                    "check_out_vn" : co_str,
                    "work_duration": duration,
                    "work_seconds" : work_sec,
                }
        except sqlite3.Error as exc:
            logger.exception(f"Lỗi SQLite khi chấm công ({employee_id}): {exc}")
            return {
                "action"       : "error",
                "message"      : "Lỗi cơ sở dữ liệu chấm công",
                "check_in_vn"  : None,
                "check_out_vn" : None,
                "work_duration": None,
                "work_seconds" : 0,
            }

    # ------------------------------------------------------------------
    # Truy vấn
    # ------------------------------------------------------------------

    def get_today(self) -> List[Dict]:
        """Lấy toàn bộ bản ghi hôm nay (GMT+7)."""
        return self._query_date(_today_vn())

    def _query_date(self, date_str: str) -> List[Dict]:
        with closing(self._conn()) as conn:
            rows = conn.execute(
                "SELECT * FROM attendance WHERE date=? ORDER BY check_in",
                (date_str,)
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_by_employee(self, employee_id: str, limit: int = 30) -> List[Dict]:
        """Lịch sử chấm công của một nhân viên."""
        with closing(self._conn()) as conn:
            rows = conn.execute(
                "SELECT * FROM attendance WHERE employee_id=? "
                "ORDER BY date DESC, check_in DESC LIMIT ?",
                (employee_id, limit)
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def _build_filter_sql(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        search: Optional[str] = None,
    ) -> tuple:
        clauses = []
        params: List[Any] = []
        if start_date:
            clauses.append("date >= ?")
            params.append(start_date.strip())
        if end_date:
            clauses.append("date <= ?")
            params.append(end_date.strip())
        if search and search.strip():
            kw = search.strip()
            clauses.append("(vn_contains(employee_id, ?) OR vn_contains(full_name, ?))")
            params.extend([kw, kw])
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where_sql, params

    def count_records(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        search: Optional[str] = None,
    ) -> int:
        """Đếm tổng số bản ghi khớp bộ lọc."""
        where_sql, params = self._build_filter_sql(start_date, end_date, search)
        sql = f"SELECT COUNT(*) FROM attendance {where_sql}"
        try:
            with closing(self._conn()) as conn:
                row = conn.execute(sql, params).fetchone()
            return int(row[0]) if row else 0
        except sqlite3.Error as exc:
            logger.error(f"Lỗi đếm bản ghi chấm công: {exc}")
            return 0

    def query_records(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        search: Optional[str] = None,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> List[Dict]:
        """Truy vấn bản ghi chấm công theo khoảng ngày, từ khóa và phân trang."""
        where_sql, params = self._build_filter_sql(start_date, end_date, search)
        sql = f"SELECT * FROM attendance {where_sql} ORDER BY date DESC, id DESC"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([int(limit), max(0, int(offset))])

        try:
            with closing(self._conn()) as conn:
                rows = conn.execute(sql, params).fetchall()
            return [self._row_to_dict(r) for r in rows]
        except sqlite3.Error as exc:
            logger.error(f"Lỗi truy vấn chấm công: {exc}")
            return []

    def get_dashboard_stats(self, target_date: Optional[str] = None) -> Dict[str, Any]:
        """
        Thống kê một ngày. `checked_in`/`checked_out` đếm theo phiên (một người có thể có nhiều phiên),
        `employees_present` đếm số nhân viên khác nhau.
        """
        day = target_date or _today_vn()
        records = self._query_date(day)
        checked_in = len(records)
        not_checked_out = sum(1 for r in records if not r.get("check_out_vn"))
        checked_out = checked_in - not_checked_out
        return {
            "date": day,
            "checked_in": checked_in,
            "not_checked_out": not_checked_out,
            "checked_out": checked_out,
            "employees_present": len({r["employee_id"] for r in records}),
        }

    def export_csv(self, records: List[Dict], output_path: str) -> bool:
        """Xuất danh sách bản ghi chấm công ra file CSV (UTF-8 BOM cho Excel tiếng Việt)."""
        try:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            fieldnames = [
                "date",
                "employee_id",
                "full_name",
                "check_in_vn",
                "check_out_vn",
                "work_duration",
                "work_seconds",
                "note",
            ]
            with open(output_path, mode="w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for r in records:
                    writer.writerow({
                        "date": r.get("date") or "",
                        "employee_id": r.get("employee_id") or "",
                        "full_name": r.get("full_name") or "",
                        "check_in_vn": r.get("check_in_vn") or "",
                        "check_out_vn": r.get("check_out_vn") or "Chưa ra",
                        "work_duration": r.get("work_duration") if r.get("check_out_vn") else "",
                        "work_seconds": r.get("work_seconds") or 0,
                        "note": r.get("note") or "",
                    })
            return True
        except OSError as exc:
            logger.error(f"Lỗi xuất CSV ({output_path}): {exc}")
            return False

    def get_today_record(self, employee_id: str) -> Optional[Dict]:
        """Bản ghi mới nhất hôm nay của một nhân viên."""
        with closing(self._conn()) as conn:
            row = conn.execute(
                "SELECT * FROM attendance WHERE employee_id=? AND date=? ORDER BY id DESC LIMIT 1",
                (employee_id, _today_vn())
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def _row_to_dict(self, row) -> Dict:
        """Chuyển SQLite Row thành dict, thêm cột hiển thị GMT+7."""
        d = dict(row)

        def _fmt(val):
            if not val or val == "unknown":
                return None
            return _parse_db_time(val, d.get("date") or _today_vn()).strftime("%H:%M:%S")

        d["check_in_vn"]    = _fmt(d.get("check_in"))
        d["check_out_vn"]   = _fmt(d.get("check_out"))
        d["work_duration"]  = _fmt_duration(d.get("work_seconds") or 0)
        return d

    # ------------------------------------------------------------------
    # In báo cáo ra console
    # ------------------------------------------------------------------

    def print_today(self):
        """In bảng chấm công hôm nay ra console."""
        rows  = self.get_today()
        today = _today_vn()
        print(f"\n{'='*65}")
        print(f"  CHẤM CÔNG NGÀY {today} (GMT+7)")
        print(f"{'='*65}")
        print(f"  {'Mã NV':<10} {'Họ tên':<22} {'Vào':<10} {'Ra':<10} {'Giờ làm'}")
        print(f"  {'-'*60}")
        if not rows:
            print("  (Chưa có dữ liệu)")
        for r in rows:
            print(
                f"  {r['employee_id']:<10} "
                f"{r['full_name']:<22} "
                f"{r['check_in_vn'] or '--:--:--':<10} "
                f"{r['check_out_vn'] or '--:--:--':<10} "
                f"{r['work_duration'] if r['check_out_vn'] else '...'}"
            )
        print(f"{'='*65}\n")
