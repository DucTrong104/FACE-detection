"""Nghiệp vụ máy chủ trung tâm trên PostgreSQL + Qdrant."""

import base64
import hashlib
import hmac
import logging
import re
import secrets
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from central.face_index import FaceIndex
from central.sessions import OPEN, Event, build_sessions
from central.settings import Settings

log = logging.getLogger("central")

SCOPES = ("pull", "attendance", "enroll", "manage", "monitor")
KIOSK_SCOPES = ("pull", "attendance", "enroll")
MAX_SAMPLES = 20
# Mọi giao dịch ghi xếp hàng qua một khóa. Nhờ đó số thứ tự thay đổi được commit đúng thứ tự
# (thiết bị không bỏ sót) và hai máy không thể đăng ký cùng một khuôn mặt cùng lúc.
_WRITE_LOCK_KEY = 0x0FACE

_DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{2,40}$")
_EMPLOYEE_ID_RE = re.compile(r"^[A-Z0-9_-]{1,64}$")


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _hash_secret(secret: str) -> str:
    # Khóa sinh ngẫu nhiên 256 bit nên SHA-256 là đủ (không phải mật khẩu người đặt)
    return hashlib.sha256(secret.encode()).hexdigest()


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.astimezone(timezone.utc).isoformat() if value is not None else None


def decode_embeddings(items: Sequence[str], dim: int) -> List[np.ndarray]:
    if not 1 <= len(items) <= MAX_SAMPLES:
        raise ApiError(422, "INVALID_EMBEDDINGS", f"Cần từ 1 đến {MAX_SAMPLES} mẫu khuôn mặt.")
    out = []
    for item in items:
        try:
            vec = np.frombuffer(base64.b64decode(item, validate=True), dtype="<f4")
        except ValueError as exc:
            raise ApiError(422, "INVALID_EMBEDDINGS", "Mẫu khuôn mặt sai định dạng.") from exc
        if vec.shape != (dim,) or not np.isfinite(vec).all() or float(np.linalg.norm(vec)) < 1e-6:
            raise ApiError(422, "INVALID_EMBEDDINGS", f"Mẫu khuôn mặt phải là vector {dim} chiều hợp lệ.")
        out.append((vec / np.linalg.norm(vec)).astype("<f4"))
    return out


class CentralService:
    def __init__(self, settings: Settings, index: Optional[FaceIndex] = None):
        self.settings = settings
        self.index = index or FaceIndex(settings)
        self.pool = ConnectionPool(
            settings.database_url, min_size=1, max_size=10, timeout=10, open=False,
            kwargs={"row_factory": dict_row}, check=ConnectionPool.check_connection,
        )
        self.central_id = ""

    # ------------------------------------------------------------------ vòng đời
    def start(self) -> None:
        self.pool.open(wait=True, timeout=30)
        with self._write() as conn:
            conn.execute(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))
            conn.execute(
                "INSERT INTO server_meta VALUES ('central_id', %s), ('schema_version', '1') ON CONFLICT DO NOTHING",
                (str(uuid.uuid4()),),
            )
            self.central_id = conn.execute(
                "SELECT value FROM server_meta WHERE key = 'central_id'"
            ).fetchone()["value"]
        self.index.ensure_collection()
        if self.index.count() == 0:
            self.rebuild_index()

    def stop(self) -> None:
        self.pool.close()
        self.index.close()

    @contextmanager
    def _write(self):
        with self.pool.connection() as conn, conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (_WRITE_LOCK_KEY,))
            yield conn

    def ready(self) -> None:
        with self.pool.connection() as conn:
            conn.execute("SELECT 1")
        self.index.ping()

    def rebuild_index(self) -> int:
        """Dựng lại chỉ mục Qdrant từ PostgreSQL."""
        n = 0
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT employee_uuid, generation_id FROM employees WHERE status = 'ACTIVE'"
            ).fetchall()
            for r in rows:
                vectors = self._load_vectors(conn, r["employee_uuid"], r["generation_id"])
                self.index.upsert(str(r["employee_uuid"]), str(r["generation_id"]), vectors)
                n += 1
        return n

    # ------------------------------------------------------------------ thiết bị
    def create_device(self, device_id: str, name: str = "", scopes: Iterable[str] = KIOSK_SCOPES) -> str:
        """Tạo thiết bị, trả về token. Token chỉ hiện một lần, máy chủ chỉ giữ mã băm."""
        scopes = sorted(set(scopes))
        if not _DEVICE_ID_RE.match(device_id):
            raise ApiError(422, "INVALID_DEVICE_ID", "Mã thiết bị chỉ gồm chữ, số, '-' và '_' (2-40 ký tự).")
        if not scopes or not set(scopes) <= set(SCOPES):
            raise ApiError(422, "INVALID_SCOPES", f"Quyền hợp lệ: {', '.join(SCOPES)}.")
        secret = secrets.token_urlsafe(32)
        with self._write() as conn:
            row = conn.execute(
                "INSERT INTO devices (device_id, name, secret_hash, scopes) VALUES (%s, %s, %s, %s) "
                "ON CONFLICT DO NOTHING RETURNING device_id",
                (device_id, name or device_id, _hash_secret(secret), scopes),
            ).fetchone()
            if row is None:
                raise ApiError(409, "DEVICE_EXISTS", f"Thiết bị '{device_id}' đã tồn tại.")
            self._audit(conn, "cli", "create_device", device_id=device_id, scopes=scopes)
        return f"{device_id}.{secret}"

    def rotate_token(self, device_id: str) -> str:
        secret = secrets.token_urlsafe(32)
        self._update_device(device_id, "rotate_token", secret_hash=_hash_secret(secret), is_active=True)
        return f"{device_id}.{secret}"

    def revoke_device(self, device_id: str) -> None:
        self._update_device(device_id, "revoke_device", is_active=False)

    def _update_device(self, device_id: str, action: str, **values: Any) -> None:
        with self._write() as conn:
            sets = ", ".join(f"{k} = %({k})s" for k in values)
            cur = conn.execute(
                f"UPDATE devices SET {sets} WHERE device_id = %(device_id)s", {**values, "device_id": device_id}
            )
            if cur.rowcount == 0:
                raise ApiError(404, "DEVICE_NOT_FOUND", f"Không có thiết bị '{device_id}'.")
            self._audit(conn, "cli", action, device_id=device_id)

    def authenticate(self, token: str) -> Dict[str, Any]:
        device_id, _, secret = token.partition(".")
        with self.pool.connection() as conn:
            row = conn.execute("SELECT * FROM devices WHERE device_id = %s", (device_id,)).fetchone()
            if row is None or not hmac.compare_digest(row["secret_hash"], _hash_secret(secret)):
                raise ApiError(401, "INVALID_TOKEN", "Token thiết bị không hợp lệ.")
            if not row["is_active"]:
                raise ApiError(401, "DEVICE_REVOKED", "Thiết bị đã bị thu hồi quyền truy cập.")
            conn.execute("UPDATE devices SET last_seen_at = now() WHERE device_id = %s", (device_id,))
        return row

    # ------------------------------------------------------------------ đăng ký
    def register(self, device_id: str, req: Dict[str, Any]) -> Dict[str, Any]:
        """Duyệt tự động đăng ký mới hoặc thay khuôn mặt. Gửi lại cùng request_id trả về kết quả cũ."""
        vectors = decode_embeddings(req["embeddings"], self.settings.embedding_dim)
        code = req["employee_id"].strip().upper()
        full_name = " ".join(req["full_name"].split())
        if not _EMPLOYEE_ID_RE.match(code) or not 1 <= len(full_name) <= 200:
            raise ApiError(422, "INVALID_EMPLOYEE", "Mã nhân viên hoặc họ tên không hợp lệ.")
        emp_uuid, gen = str(req["employee_uuid"]), str(req["generation_id"])

        retired_generation = None
        with self._write() as conn:
            done = self._previous_response(conn, req["request_id"])
            if done is not None:
                return done
            current = conn.execute("SELECT * FROM employees WHERE employee_uuid = %s", (emp_uuid,)).fetchone()
            response = self._decide(conn, req, code, vectors, current)
            if response is None:
                version = (current["version"] + 1) if current else 1
                # Qdrant trước, PostgreSQL sau: nếu dừng giữa chừng, điểm thừa bị bỏ qua khi tra trùng
                self.index.upsert(emp_uuid, gen, vectors)
                conn.execute(
                    "INSERT INTO employees (employee_uuid, employee_id, full_name, version, status, generation_id, "
                    "model_version, origin_device) VALUES (%s, %s, %s, %s, 'ACTIVE', %s, %s, %s) "
                    "ON CONFLICT (employee_uuid) DO UPDATE SET full_name = EXCLUDED.full_name, "
                    "version = EXCLUDED.version, generation_id = EXCLUDED.generation_id, updated_at = now()",
                    (emp_uuid, code, full_name, version, gen, req["model_version"], device_id),
                )
                conn.execute("DELETE FROM face_embeddings WHERE employee_uuid = %s", (emp_uuid,))
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO face_embeddings VALUES (%s, %s, %s, %s)",
                        [(emp_uuid, gen, i, v.tobytes()) for i, v in enumerate(vectors)],
                    )
                self._publish(conn, "employee", [emp_uuid])
                if current and str(current["generation_id"]) != gen:
                    retired_generation = str(current["generation_id"])
                response = {
                    "status": "APPROVED", "reason_code": None, "message": "Đã duyệt.",
                    "employee_uuid": emp_uuid, "version": version,
                }
            self._save_response(conn, device_id, "register", req, emp_uuid, code, response)
        if retired_generation:
            self._drop_generation(retired_generation)
        return response

    def _decide(self, conn, req, code, vectors, current) -> Optional[Dict[str, Any]]:
        """None nếu được duyệt, ngược lại là câu trả lời từ chối/gộp."""

        def reject(reason: str, message: str, status: str = "REJECTED", target: Any = None) -> Dict[str, Any]:
            return {
                "status": status, "reason_code": reason, "message": message,
                "employee_uuid": str(target or req["employee_uuid"]), "version": None,
            }

        if req["model_version"] != self.settings.model_version:
            return reject(
                "MODEL_MISMATCH",
                f"Máy chủ dùng model '{self.settings.model_version}', thiết bị gửi '{req['model_version']}'.",
            )
        if current is not None:
            if current["status"] != "ACTIVE":
                return reject("EMPLOYEE_DISABLED", "Nhân viên đã bị vô hiệu hóa.")
            if current["employee_id"] != code:
                return reject("CODE_CHANGED", "Không thể đổi mã của nhân viên đã đăng ký.")
            if current["version"] != req["base_version"]:
                return reject("STALE_VERSION", "Dữ liệu trên máy chủ mới hơn dữ liệu của thiết bị.")

        matches = self._active_matches(conn, vectors)
        same_code = conn.execute(
            "SELECT employee_uuid, full_name FROM employees "
            "WHERE employee_id = %s AND status = 'ACTIVE' AND employee_uuid <> %s",
            (code, str(req["employee_uuid"])),
        ).fetchone()
        if same_code is not None:
            if str(same_code["employee_uuid"]) in matches:
                return reject(
                    "ALREADY_REGISTERED", "Cùng mã và cùng khuôn mặt: dùng hồ sơ đã có trên máy chủ.",
                    status="MERGED", target=same_code["employee_uuid"],
                )
            return reject("CODE_TAKEN", f"Mã '{code}' đã thuộc về {same_code['full_name']}.")
        matches.pop(str(req["employee_uuid"]), None)
        if matches:
            other = max(matches.values(), key=lambda m: m["similarity"])
            return reject(
                "FACE_DUPLICATE",
                f"Khuôn mặt trùng với {other['full_name']} ({other['employee_id']}), "
                f"giống {other['similarity']:.0%}.",
            )
        return None

    def _active_matches(self, conn, vectors) -> Dict[str, Dict[str, Any]]:
        """Nhân viên đang hoạt động có khuôn mặt giống; bỏ qua điểm Qdrant không khớp PostgreSQL."""
        best: Dict[tuple, float] = {}
        for vec in vectors:
            for hit in self.index.search(vec, self.settings.similarity_threshold):
                key = (hit.employee_uuid, hit.generation_id)
                best[key] = max(best.get(key, 0.0), hit.similarity)
        if not best:
            return {}
        rows = conn.execute(
            "SELECT employee_uuid, generation_id, employee_id, full_name FROM employees "
            "WHERE status = 'ACTIVE' AND employee_uuid = ANY(%s)",
            ([uuid.UUID(k[0]) for k in best],),
        ).fetchall()
        out = {}
        for r in rows:
            sim = best.get((str(r["employee_uuid"]), str(r["generation_id"])))
            if sim is not None:
                out[str(r["employee_uuid"])] = {**r, "similarity": sim}
        return out

    def disable(self, device_id: str, employee_uuid: str, request_id: str) -> Dict[str, Any]:
        """Vô hiệu hóa nhân viên trên mọi máy và xóa dữ liệu khuôn mặt; giữ lịch sử chấm công."""
        with self._write() as conn:
            done = self._previous_response(conn, request_id)
            if done is not None:
                return done
            row = conn.execute("SELECT * FROM employees WHERE employee_uuid = %s", (employee_uuid,)).fetchone()
            if row is None:
                raise ApiError(404, "EMPLOYEE_NOT_FOUND", "Không tìm thấy nhân viên.")
            generation = str(row["generation_id"]) if row["generation_id"] else None
            if row["status"] == "ACTIVE":
                conn.execute(
                    "UPDATE employees SET status = 'DISABLED', version = version + 1, generation_id = NULL, "
                    "disabled_at = now(), updated_at = now() WHERE employee_uuid = %s",
                    (employee_uuid,),
                )
                conn.execute("DELETE FROM face_embeddings WHERE employee_uuid = %s", (employee_uuid,))
                self._publish(conn, "employee", [employee_uuid])
            response = {
                "status": "APPROVED", "reason_code": None, "message": "Đã vô hiệu hóa.",
                "employee_uuid": employee_uuid, "version": row["version"] + (row["status"] == "ACTIVE"),
            }
            self._save_response(
                conn, device_id, "disable", {"request_id": request_id}, employee_uuid, row["employee_id"], response
            )
        if generation:
            self._drop_generation(generation)
        return response

    def _drop_generation(self, generation_id: str) -> None:
        try:
            self.index.delete_generation(generation_id)
        except Exception as exc:  # điểm thừa vô hại vì luôn được đối chiếu với PostgreSQL
            log.warning("Chưa dọn được vector cũ %s: %s", generation_id, exc)

    @staticmethod
    def _previous_response(conn, request_id) -> Optional[Dict[str, Any]]:
        row = conn.execute(
            "SELECT response FROM registration_requests WHERE request_id = %s", (str(request_id),)
        ).fetchone()
        return row["response"] if row else None

    def _save_response(self, conn, device_id, operation, req, emp_uuid, code, response) -> None:
        conn.execute(
            "INSERT INTO registration_requests (request_id, device_id, operation, employee_uuid, employee_id, "
            "response) VALUES (%s, %s, %s, %s, %s, %s)",
            (str(req["request_id"]), device_id, operation, emp_uuid, code, Jsonb(response)),
        )
        self._audit(conn, device_id, operation, employee_id=code, **response)

    # ------------------------------------------------------------------ chấm công
    def ingest_attendance(
        self, device_id: str, sent_at: datetime, events: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Nhận một lô sự kiện. Mỗi sự kiện được trả lời riêng nên một dòng lỗi không chặn cả lô."""
        offset = (sent_at - datetime.now(timezone.utc)).total_seconds()
        results: List[Dict[str, Any]] = []
        touched: Dict[str, List[str]] = {}
        with self._write() as conn:
            for raw in events:
                event_id = str(raw.get("event_id", ""))

                def reply(status: str, reason: Optional[str] = None) -> None:
                    results.append({"event_id": event_id, "status": status, "reason_code": reason})

                try:
                    uuid.UUID(event_id)
                    emp_uuid = str(uuid.UUID(str(raw["employee_uuid"])))
                    occurred = datetime.fromisoformat(raw["occurred_at"])
                    if raw["event_type"] not in ("check_in", "check_out") or occurred.tzinfo is None:
                        raise ValueError
                except (KeyError, TypeError, ValueError):
                    reply("REJECTED", "INVALID_EVENT")
                    continue
                emp = conn.execute(
                    "SELECT status, disabled_at FROM employees WHERE employee_uuid = %s", (emp_uuid,)
                ).fetchone()
                if emp is None:
                    reply("REJECTED", "UNKNOWN_EMPLOYEE")
                    continue
                review = None
                if abs(offset) > self.settings.max_clock_skew_seconds:
                    review = "CLOCK_SKEW"
                elif emp["status"] == "DISABLED" and occurred > emp["disabled_at"]:
                    review = "EMPLOYEE_DISABLED"
                inserted = conn.execute(
                    "INSERT INTO attendance_events (event_id, employee_uuid, device_id, event_type, occurred_at, "
                    "clock_offset_seconds, review_reason) VALUES (%s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT DO NOTHING RETURNING event_id",
                    (event_id, emp_uuid, device_id, raw["event_type"], occurred, offset, review),
                ).fetchone()
                reply("ACCEPTED" if inserted else "ALREADY_RECEIVED")
                touched.setdefault(emp_uuid, []).append(event_id)
            for emp_uuid, event_ids in sorted(touched.items()):
                self._recompute_sessions(conn, emp_uuid, event_ids)
        return results

    def _recompute_sessions(self, conn, emp_uuid: str, new_event_ids: List[str]) -> None:
        rows = conn.execute(
            "SELECT event_id, event_type, occurred_at, device_id, outcome FROM attendance_events "
            "WHERE employee_uuid = %s", (emp_uuid,),
        ).fetchall()
        events = [Event(str(r["event_id"]), r["event_type"], r["occurred_at"], r["device_id"]) for r in rows]
        sessions, outcomes = build_sessions(events, timedelta(hours=self.settings.max_shift_hours))

        for r in rows:
            if r["outcome"] != outcomes[str(r["event_id"])]:
                conn.execute(
                    "UPDATE attendance_events SET outcome = %s WHERE event_id = %s",
                    (outcomes[str(r["event_id"])], r["event_id"]),
                )
        old = {
            str(r["session_uid"]): (r["status"], r["check_out"], r["out_device"])
            for r in conn.execute("SELECT * FROM attendance_sessions WHERE employee_uuid = %s", (emp_uuid,))
        }
        changed = {s.session_uid for s in sessions if old.get(s.session_uid) != (s.status, s.check_out, s.out_device)}
        for s in sessions:
            if s.session_uid in changed:
                conn.execute(
                    "INSERT INTO attendance_sessions VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (session_uid) DO UPDATE SET check_out = EXCLUDED.check_out, "
                    "work_seconds = EXCLUDED.work_seconds, status = EXCLUDED.status, "
                    "out_device = EXCLUDED.out_device",
                    (s.session_uid, emp_uuid, s.work_date, s.check_in, s.check_out, s.work_seconds, s.status,
                     s.in_device, s.out_device),
                )
        # Máy vừa gửi có thể đang giữ kết quả khác (vd. cấu hình giờ ca khác máy chủ),
        # nên phát lại cả phiên liên quan dù trên máy chủ nó không đổi.
        by_id = {e.event_id: e for e in events}
        for event_id in new_event_ids:
            at = by_id[event_id].occurred_at
            before = [s for s in sessions if s.check_in <= at and s.status != "DUPLICATE"]
            if before:
                changed.add(max(before, key=lambda s: s.check_in).session_uid)
        # Phiên đang mở phát sau cùng, để thiết bị đóng phiên cũ trước khi mở phiên mới
        self._publish(conn, "session", [
            s.session_uid for s in sorted(sessions, key=lambda s: (s.status == OPEN, s.check_in))
            if s.session_uid in changed
        ])

    # ------------------------------------------------------------------ phân phối thay đổi
    @staticmethod
    def _publish(conn, entity_type: str, ids: Iterable[str]) -> None:
        for entity_id in ids:
            conn.execute(
                "INSERT INTO change_log VALUES (%s, %s, nextval('change_seq')) "
                "ON CONFLICT (entity_type, entity_id) DO UPDATE SET seq = EXCLUDED.seq",
                (entity_type, entity_id),
            )

    def changes(self, cursor: int, limit: int) -> Dict[str, Any]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM change_log WHERE seq > %s ORDER BY seq LIMIT %s", (cursor, limit + 1)
            ).fetchall()
            has_more, rows = len(rows) > limit, rows[:limit]
            sessions = self._session_payloads(conn, [r["entity_id"] for r in rows if r["entity_type"] == "session"])
            items = []
            for r in rows:
                key = str(r["entity_id"])
                data = self._employee_payload(conn, key) if r["entity_type"] == "employee" else sessions[key]
                items.append({"seq": r["seq"], "type": r["entity_type"], "data": data})
        return {"changes": items, "next_cursor": rows[-1]["seq"] if rows else cursor, "has_more": has_more}

    def ack(self, device_id: str, cursor: int, status: Dict[str, Any]) -> Dict[str, Any]:
        """Thiết bị xác nhận đã áp dụng xong tới `cursor` và báo tình trạng của mình."""
        with self.pool.connection() as conn:
            latest = conn.execute("SELECT COALESCE(MAX(seq), 0) AS seq FROM change_log").fetchone()["seq"]
            if cursor > latest:
                raise ApiError(409, "CURSOR_AHEAD", "Con trỏ của thiết bị vượt quá dữ liệu máy chủ.")
            offset = (status["sent_at"] - datetime.now(timezone.utc)).total_seconds()
            conn.execute(
                "UPDATE devices SET acked_cursor = %s, acked_at = now(), clock_offset_seconds = %s, "
                "pending_attendance = %s, pending_registrations = %s, app_version = %s, last_error = %s "
                "WHERE device_id = %s",
                (cursor, offset, status["pending_attendance"], status["pending_registrations"],
                 status["app_version"], status["last_error"][:500], device_id),
            )
        return {"latest_cursor": latest}

    def employee(self, employee_uuid: str) -> Dict[str, Any]:
        with self.pool.connection() as conn:
            data = self._employee_payload(conn, employee_uuid)
        if data is None:
            raise ApiError(404, "EMPLOYEE_NOT_FOUND", "Không tìm thấy nhân viên.")
        return data

    @staticmethod
    def _load_vectors(conn, employee_uuid, generation_id) -> List[np.ndarray]:
        rows = conn.execute(
            "SELECT vector FROM face_embeddings WHERE employee_uuid = %s AND generation_id = %s "
            "ORDER BY sample_index", (employee_uuid, generation_id),
        ).fetchall()
        return [np.frombuffer(r["vector"], dtype="<f4") for r in rows]

    def _employee_payload(self, conn, employee_uuid: str) -> Optional[Dict[str, Any]]:
        # Một câu lệnh duy nhất để khuôn mặt luôn khớp đúng phiên bản hồ sơ
        row = conn.execute(
            "SELECT e.*, ARRAY(SELECT f.vector FROM face_embeddings f WHERE f.employee_uuid = e.employee_uuid "
            "AND f.generation_id = e.generation_id ORDER BY f.sample_index) AS vectors "
            "FROM employees e WHERE e.employee_uuid = %s", (employee_uuid,),
        ).fetchone()
        if row is None:
            return None
        return {
            "employee_uuid": str(row["employee_uuid"]),
            "employee_id": row["employee_id"],
            "full_name": row["full_name"],
            "version": row["version"],
            "status": row["status"],
            "generation_id": str(row["generation_id"]) if row["generation_id"] else None,
            "model_version": row["model_version"],
            "embeddings": [base64.b64encode(v).decode() for v in row["vectors"]],
        }

    @staticmethod
    def _session_dict(r: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "session_uid": str(r["session_uid"]), "employee_uuid": str(r["employee_uuid"]),
            "employee_id": r["employee_id"], "full_name": r["full_name"], "work_date": r["work_date"].isoformat(),
            "check_in": _iso(r["check_in"]), "check_out": _iso(r["check_out"]), "work_seconds": r["work_seconds"],
            "status": r["status"], "in_device": r["in_device"], "out_device": r["out_device"],
        }

    def _session_payloads(self, conn, ids: List[uuid.UUID]) -> Dict[str, Dict[str, Any]]:
        if not ids:
            return {}
        rows = conn.execute(
            "SELECT s.*, e.employee_id, e.full_name FROM attendance_sessions s JOIN employees e "
            "USING (employee_uuid) WHERE s.session_uid = ANY(%s)", (ids,),
        ).fetchall()
        return {str(r["session_uid"]): self._session_dict(r) for r in rows}

    # ------------------------------------------------------------------ theo dõi
    def overview(self) -> Dict[str, Any]:
        with self.pool.connection() as conn:
            latest = conn.execute("SELECT COALESCE(MAX(seq), 0) AS seq FROM change_log").fetchone()["seq"]
            devices = conn.execute(
                "SELECT d.device_id, d.name, d.scopes, d.is_active, d.last_seen_at, d.acked_cursor, d.acked_at, "
                "d.clock_offset_seconds, d.pending_attendance, d.pending_registrations, d.app_version, d.last_error, "
                "(SELECT COUNT(*) FROM change_log c WHERE c.seq > d.acked_cursor) AS behind "
                "FROM devices d ORDER BY d.device_id"
            ).fetchall()
            employees = conn.execute(
                "SELECT e.employee_uuid, e.employee_id, e.full_name, e.status, e.version, e.origin_device, "
                "e.updated_at, (SELECT COUNT(*) FROM devices d WHERE d.is_active AND 'pull' = ANY(d.scopes) "
                "AND d.acked_cursor >= c.seq) AS synced_devices "
                "FROM employees e JOIN change_log c ON c.entity_type = 'employee' AND c.entity_id = e.employee_uuid "
                "ORDER BY e.employee_id, e.created_at"
            ).fetchall()
            totals = conn.execute(
                "SELECT (SELECT COUNT(*) FROM attendance_events) AS events, "
                "(SELECT COUNT(*) FROM attendance_sessions WHERE status <> 'DUPLICATE') AS sessions, "
                "(SELECT COUNT(*) FROM attendance_events WHERE outcome <> 'OK' OR review_reason IS NOT NULL) "
                "AS needs_review"
            ).fetchone()
        for d in devices:
            d["last_seen_at"], d["acked_at"] = _iso(d["last_seen_at"]), _iso(d["acked_at"])
        for e in employees:
            e["employee_uuid"], e["updated_at"] = str(e["employee_uuid"]), _iso(e["updated_at"])
        pull_devices = sum(1 for d in devices if d["is_active"] and "pull" in d["scopes"])
        return {
            "latest_cursor": latest, "pull_devices": pull_devices, "devices": devices, "employees": employees,
            **totals,
        }

    def sessions_between(self, start: str, end: str) -> List[Dict[str, Any]]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT s.*, e.employee_id, e.full_name FROM attendance_sessions s JOIN employees e "
                "USING (employee_uuid) WHERE s.work_date BETWEEN %s AND %s ORDER BY s.check_in", (start, end),
            ).fetchall()
        return [self._session_dict(r) for r in rows]

    def events_needing_review(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT v.event_id, e.employee_id, e.full_name, v.device_id, v.event_type, v.occurred_at, "
                "v.received_at, v.clock_offset_seconds, v.outcome, v.review_reason FROM attendance_events v "
                "JOIN employees e USING (employee_uuid) WHERE v.outcome <> 'OK' OR v.review_reason IS NOT NULL "
                "ORDER BY v.occurred_at DESC LIMIT %s", (limit,),
            ).fetchall()
        for r in rows:
            r["event_id"] = str(r["event_id"])
            r["occurred_at"], r["received_at"] = _iso(r["occurred_at"]), _iso(r["received_at"])
        return rows

    @staticmethod
    def _audit(conn, actor: str, action: str, **detail: Any) -> None:
        conn.execute(
            "INSERT INTO audit_log (actor, action, detail) VALUES (%s, %s, %s)", (actor, action, Jsonb(detail))
        )
