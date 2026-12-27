"""Trạng thái đồng bộ của thiết bị, lưu chung file SQLite với bảng chấm công."""

import uuid
from contextlib import closing
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional

from core.attendance_db import AttendanceDB, _to_vn

# Khớp với chuỗi AttendanceDB dùng khi tự đóng phiên quên check-out
_AUTO_CLOSED_NOTE = "Tự động đóng do quên check-out ngày trước"


class RegistrationSyncStatus(str, Enum):
    """Trạng thái hồ sơ so với máy chủ trung tâm (tách khỏi RegistrationStatus của pipeline)."""

    PENDING = "pending"                  # đã đăng ký ở máy này, chờ máy chủ duyệt
    SYNCED = "synced"                    # khớp máy chủ
    REJECTED = "rejected"                # máy chủ từ chối, máy này không nhận diện nữa
    DISABLE_PENDING = "disable_pending"  # đã xóa ở máy này, chờ vô hiệu hóa trên máy chủ
    DISABLED = "disabled"                # đã vô hiệu hóa trên mọi máy


class SyncStore:
    def __init__(self, db: AttendanceDB):
        self._db = db

    # ------------------------------------------------------------------ khóa/giá trị
    def get_state(self, key: str, default: str = "") -> str:
        with closing(self._db._conn()) as conn:
            row = conn.execute("SELECT value FROM sync_state WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def set_state(self, key: str, value: Any) -> None:
        with self._db._transaction() as conn:
            conn.execute("INSERT OR REPLACE INTO sync_state VALUES (?, ?)", (key, str(value)))

    # ------------------------------------------------------------------ nhân viên
    def employees(self, *statuses: RegistrationSyncStatus) -> List[Dict[str, Any]]:
        sql, args = "SELECT * FROM sync_employees", []
        if statuses:
            sql += f" WHERE status IN ({','.join('?' * len(statuses))})"
            args = [s.value for s in statuses]
        with closing(self._db._conn()) as conn:
            return [dict(r) for r in conn.execute(sql + " ORDER BY updated_at, employee_id", args)]

    def get_employee(self, employee_uuid: str) -> Optional[Dict[str, Any]]:
        with closing(self._db._conn()) as conn:
            row = conn.execute("SELECT * FROM sync_employees WHERE employee_uuid=?", (employee_uuid,)).fetchone()
        return dict(row) if row else None

    def save_employee(
        self, employee_uuid: str, employee_id: str, full_name: str, status: RegistrationSyncStatus,
        generation_id: Optional[str], central_version: int, reason: str = "",
    ) -> None:
        with self._db._transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO sync_employees VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (employee_uuid, employee_id, full_name, status.value, generation_id, int(central_version),
                 reason, datetime.now(timezone.utc).isoformat()),
            )

    def delete_employee(self, employee_uuid: str) -> None:
        with self._db._transaction() as conn:
            conn.execute("DELETE FROM sync_employees WHERE employee_uuid=?", (employee_uuid,))

    def has_pending_registration(self, employee_uuid: str, employee_id: str) -> bool:
        with closing(self._db._conn()) as conn:
            return conn.execute(
                "SELECT 1 FROM sync_employees WHERE (employee_uuid=? OR employee_id=?) AND status IN (?, ?)",
                (employee_uuid, employee_id, RegistrationSyncStatus.PENDING.value,
                 RegistrationSyncStatus.DISABLE_PENDING.value),
            ).fetchone() is not None

    def merge_identity(self, old_uuid: str, new_uuid: str) -> None:
        """Máy chủ đã có hồ sơ của đúng người này: chuyển chấm công sang định danh trung tâm."""
        with self._db._transaction() as conn:
            conn.execute("UPDATE attendance SET employee_uuid=? WHERE employee_uuid=?", (new_uuid, old_uuid))
            conn.execute("UPDATE attendance_outbox SET employee_uuid=? WHERE employee_uuid=?", (new_uuid, old_uuid))
            conn.execute("DELETE FROM sync_employees WHERE employee_uuid=?", (old_uuid,))

    # ------------------------------------------------------------------ outbox chấm công
    def pending_events(self, limit: int) -> List[Dict[str, Any]]:
        """Sự kiện chờ gửi, trừ những người còn đợi máy chủ duyệt đăng ký."""
        with closing(self._db._conn()) as conn:
            return [dict(r) for r in conn.execute(
                "SELECT * FROM attendance_outbox o WHERE status='pending' AND NOT EXISTS ("
                "  SELECT 1 FROM sync_employees e WHERE e.status=? "
                "  AND (e.employee_uuid=o.employee_uuid OR (o.employee_uuid IS NULL AND e.employee_id=o.employee_id))"
                ") ORDER BY id LIMIT ?",
                (RegistrationSyncStatus.PENDING.value, limit),
            )]

    def set_event_uuid(self, event_id: str, employee_uuid: str) -> None:
        with self._db._transaction() as conn:
            conn.execute("UPDATE attendance_outbox SET employee_uuid=? WHERE event_id=?", (employee_uuid, event_id))

    def complete_events(self, event_ids: Iterable[str]) -> None:
        with self._db._transaction() as conn:
            conn.executemany("DELETE FROM attendance_outbox WHERE event_id=?", [(e,) for e in event_ids])

    def reject_event(self, event_id: str, reason: str) -> None:
        """Giữ lại sự kiện bị từ chối để quản trị viên xem; đóng phiên cục bộ nếu còn mở."""
        with self._db._transaction() as conn:
            conn.execute(
                "UPDATE attendance_outbox SET status='rejected', reason=? WHERE event_id=?", (reason, event_id)
            )
            conn.execute(
                "UPDATE attendance SET sync_status='rejected', note='Máy chủ từ chối: ' || ?, "
                "work_seconds=CASE WHEN check_out='unknown' THEN 0 ELSE work_seconds END, "
                "check_out=CASE WHEN check_out='unknown' THEN check_in ELSE check_out END "
                "WHERE session_uid=(SELECT session_uid FROM attendance_outbox WHERE event_id=?)",
                (reason, event_id),
            )

    def counts(self) -> Dict[str, int]:
        with closing(self._db._conn()) as conn:
            events = dict(conn.execute("SELECT status, COUNT(*) FROM attendance_outbox GROUP BY status").fetchall())
            emps = dict(conn.execute("SELECT status, COUNT(*) FROM sync_employees GROUP BY status").fetchall())
        return {
            "pending_attendance": events.get("pending", 0),
            "rejected_attendance": events.get("rejected", 0),
            "pending_registrations": emps.get("pending", 0) + emps.get("disable_pending", 0),
            "rejected_registrations": emps.get("rejected", 0),
            "synced_employees": emps.get("synced", 0),
        }

    # ------------------------------------------------------------------ nhận phiên từ máy chủ
    def apply_session(self, s: Dict[str, Any]) -> bool:
        """
        Ghi phiên theo kết luận của máy chủ. Trả về False (chưa áp dụng) khi nhân viên còn sự kiện
        chưa gửi: máy này đang biết nhiều hơn máy chủ, phải gửi lên trước.
        """
        check_in = _to_vn(datetime.fromisoformat(s["check_in"]))
        ci = check_in.strftime("%H:%M:%S")
        notes = []
        if s["status"] == "OPEN":
            co = "unknown"
        elif s["status"] == "AUTO_CLOSED":
            co = "23:59:59"
            notes.append(_AUTO_CLOSED_NOTE)
        elif s["status"] == "DUPLICATE":
            co = ci
            notes.append("Check-in trùng với phiên đang mở ở máy khác")
        else:
            check_out = _to_vn(datetime.fromisoformat(s["check_out"]))
            co = check_out.strftime("%H:%M:%S")
            if check_out.date() != check_in.date():
                notes.append(f"Ca qua đêm (ra ngày {check_out:%Y-%m-%d})")
        if s["out_device"] and s["out_device"] != s["in_device"]:
            notes.append(f"Vào ở {s['in_device']}, ra ở {s['out_device']}")

        with self._db._transaction() as conn:
            if conn.execute(
                "SELECT 1 FROM attendance_outbox WHERE status='pending' AND (employee_uuid=? OR session_uid=?)",
                (s["employee_uuid"], s["session_uid"]),
            ).fetchone():
                return False
            if co == "unknown":
                # Mỗi mã chỉ có một phiên mở. Phiên cũ sẽ được máy chủ gửi kết luận riêng.
                conn.execute(
                    "UPDATE attendance SET check_out=check_in, work_seconds=0, "
                    "note='Đã có phiên khác trên máy chủ' "
                    "WHERE employee_id=? AND session_uid IS NOT ? AND (check_out IS NULL OR check_out='unknown')",
                    (s["employee_id"], s["session_uid"]),
                )
            conn.execute(
                "INSERT INTO attendance (employee_id, full_name, check_in, check_out, work_seconds, date, note, "
                "session_uid, employee_uuid, sync_status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'synced') "
                "ON CONFLICT(session_uid) DO UPDATE SET check_in=excluded.check_in, check_out=excluded.check_out, "
                "work_seconds=excluded.work_seconds, date=excluded.date, note=excluded.note, "
                "employee_uuid=excluded.employee_uuid, sync_status='synced'",
                (s["employee_id"], s["full_name"], ci, co, s["work_seconds"], s["work_date"], " | ".join(notes),
                 s["session_uid"], s["employee_uuid"]),
            )
        return True

    # ------------------------------------------------------------------ chuyển dữ liệu cũ
    def history_to_migrate(self) -> List[Dict[str, Any]]:
        with closing(self._db._conn()) as conn:
            return [dict(r) for r in conn.execute(
                "SELECT * FROM attendance WHERE sync_status IS NULL AND check_in IS NOT NULL ORDER BY date, id"
            )]

    def enqueue_history(self, row: Dict[str, Any], employee_uuid: str, check_in: datetime,
                        check_out: Optional[datetime]) -> None:
        """Đưa một dòng chấm công cũ vào outbox. Chạy lại không tạo sự kiện trùng."""
        with self._db._transaction() as conn:
            current = conn.execute("SELECT * FROM attendance WHERE id=?", (row["id"],)).fetchone()
            if current is None or current["sync_status"] is not None:
                return
            session_uid = current["session_uid"] or str(uuid.uuid4())
            eid = row["employee_id"]
            self._db._enqueue_event(conn, session_uid, session_uid, eid, employee_uuid, "check_in", check_in)
            if check_out is not None:
                self._db._enqueue_event(
                    conn, str(uuid.uuid4()), session_uid, eid, employee_uuid, "check_out", check_out
                )
            conn.execute(
                "UPDATE attendance SET session_uid=?, employee_uuid=?, sync_status='pending' WHERE id=?",
                (session_uid, employee_uuid, row["id"]),
            )
