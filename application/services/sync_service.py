"""
Một vòng đồng bộ của thiết bị: đối soát → gửi lên → nhận về → xác nhận.

Mọi bước đều làm lại được: mất mạng, tắt máy hay máy chủ khởi động lại ở bất kỳ đâu
thì vòng sau tiếp tục từ chỗ dở, không mất và không ghi trùng.
"""

import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional, Tuple

from loguru import logger

from application.services.sync_client import (
    CentralClient,
    SyncConfigError,
    SyncError,
    SyncRejected,
    decode_embeddings,
)
from core.attendance_db import AttendanceDB
from core.config import config
from core.sync_store import RegistrationSyncStatus as Status
from core.sync_store import SyncStore
from core.vector_store import LIFECYCLE_GENERATION_READY, VectorStore

APP_VERSION = "2.2.0"


class SyncService:
    EVENT_BATCH = 100

    def __init__(
        self, db: AttendanceDB, store: VectorStore, client: CentralClient,
        on_removed: Optional[Callable[[str], Any]] = None,
    ):
        self.store = SyncStore(db)
        self._vectors = store
        self._client = client
        self._on_removed = on_removed or (lambda _employee_id: None)
        self._checked_server = False
        self._checked_legacy = False
        # Giữ khi kiểm tra rồi đổi trạng thái hồ sơ, để lệnh xóa từ giao diện không bị ghi đè
        self._mutex = threading.RLock()
        self.clock_offset: Optional[float] = None

    # ------------------------------------------------------------------ một vòng
    def run_once(self) -> Dict[str, Any]:
        try:
            return self._cycle()
        except Exception:
            self._checked_server = False  # có thể máy chủ vừa bị thay hoặc cài lại
            raise

    def _cycle(self) -> Dict[str, Any]:
        self._find_unsent()  # không cần mạng, để số liệu chờ gửi vẫn đúng khi offline
        self._check_server()
        self._restore_missing()
        errors = self._push_disables() + self._push_registrations()
        self._push_attendance()
        applied = self._pull()
        counts = self.store.counts()
        ack = self._client.ack(
            self.cursor,
            pending_attendance=counts["pending_attendance"],
            pending_registrations=counts["pending_registrations"],
            app_version=APP_VERSION,
            last_error="; ".join(errors),
        )
        self._measure_clock(ack["server_time"])
        return {"applied": applied, "errors": errors, **counts}

    @property
    def cursor(self) -> int:
        return int(self.store.get_state("cursor", "0"))

    def _check_server(self) -> None:
        if self._checked_server:
            return
        info = self._client.info()
        self._measure_clock(info["server_time"])
        if info["model_version"] != config.INSIGHTFACE_MODEL:
            raise SyncConfigError(
                f"Máy này dùng model '{config.INSIGHTFACE_MODEL}' nhưng máy chủ dùng '{info['model_version']}'."
            )
        known = self.store.get_state("central_id")
        if known and known != info["central_id"]:
            raise SyncConfigError(
                "Đây không phải máy chủ đã từng đồng bộ (máy chủ bị cài lại hoặc sai địa chỉ). "
                "Nếu đúng là muốn đổi: python scripts/sync_device.py --reset-server"
            )
        if not known:
            self.store.set_state("central_id", info["central_id"])
        self._checked_server = True

    def _measure_clock(self, server_time: str) -> None:
        """Độ lệch đồng hồ (giây), dương nếu máy này chạy nhanh hơn máy chủ."""
        self.clock_offset = (datetime.now(timezone.utc) - datetime.fromisoformat(server_time)).total_seconds()

    def reset_server(self) -> None:
        """Quên máy chủ cũ: mọi hồ sơ được gửi lại lên máy chủ mới."""
        for rec in self.store.employees():
            self.store.delete_employee(rec["employee_uuid"])
        self.store.set_state("cursor", 0)
        self.store.set_state("central_id", "")
        self._checked_server = False

    # ------------------------------------------------------------------ đối soát
    def _find_unsent(self) -> None:
        """So Qdrant cục bộ với sổ đồng bộ để tìm việc cần gửi, kể cả đăng ký làm bằng công cụ dòng lệnh."""
        if not self._checked_legacy:
            self._upgrade_legacy_employees()
            self._checked_legacy = True

        local, known = self._local_and_known()
        for emp_uuid, meta in local.items():
            if meta.get("lifecycle_state") != LIFECYCLE_GENERATION_READY:
                continue
            rec, gen = known.get(emp_uuid), meta["active_generation"]
            status = Status(rec["status"]) if rec else None
            if status == Status.DISABLED:
                self._remove_local(meta["employee_id"], emp_uuid)
            elif rec is None or (status != Status.DISABLE_PENDING and rec["generation_id"] != gen):
                self.store.save_employee(
                    emp_uuid, meta["employee_id"], meta["full_name"], Status.PENDING, gen,
                    rec["central_version"] if rec else 0,
                )

    def _local_and_known(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        # Đọc Qdrant trước, sổ đồng bộ sau: lệnh xóa luôn ghi sổ trước khi xóa khuôn mặt
        local = {m["employee_uuid"]: m for m in self._vectors.get_all_employee_meta() if m.get("employee_uuid")}
        return local, {r["employee_uuid"]: r for r in self.store.employees()}

    def _restore_missing(self) -> None:
        """Hồ sơ có trong sổ nhưng mất khỏi Qdrant: tải lại, hoặc bỏ nếu chưa từng lên máy chủ."""
        local, known = self._local_and_known()
        for emp_uuid, rec in known.items():
            if emp_uuid in local:
                continue
            status = Status(rec["status"])
            if status == Status.SYNCED:
                logger.warning(f"Thiếu khuôn mặt của {rec['employee_id']} ở máy này, tải lại từ máy chủ.")
                self._apply_employee(self._client.employee(emp_uuid))
            elif status == Status.REJECTED or (status == Status.PENDING and rec["central_version"] == 0):
                self.store.delete_employee(emp_uuid)

    def _upgrade_legacy_employees(self) -> None:
        ready = {
            m["employee_id"] for m in self._vectors.get_all_employee_meta()
            if m.get("lifecycle_state") == LIFECYCLE_GENERATION_READY
        }
        for emp in self._vectors.get_all_employees():
            if emp["employee_id"] not in ready:
                try:
                    self._vectors.migrate_legacy_employee(emp["employee_id"])
                except Exception as exc:
                    logger.error(f"Không nâng cấp được dữ liệu cũ của {emp['employee_id']}: {exc}")

    # ------------------------------------------------------------------ gửi lên
    def _push_registrations(self) -> list:
        errors = []
        for rec in self.store.employees(Status.PENDING):
            eid, emp_uuid, gen = rec["employee_id"], rec["employee_uuid"], rec["generation_id"]
            vectors = self._vectors.get_active_vectors(eid)
            meta = self._vectors.get_employee_meta(eid) or {}
            if not vectors or meta.get("active_generation") != gen:
                continue  # vừa đổi khuôn mặt, vòng sau đối soát lại
            try:
                res = self._client.register(
                    vectors,
                    # Tất định theo thế hệ: gửi lại sau khi mất phản hồi vẫn là cùng một yêu cầu
                    request_id=str(uuid.uuid5(uuid.UUID(gen), "register")),
                    employee_uuid=emp_uuid, employee_id=eid, full_name=rec["full_name"],
                    base_version=rec["central_version"], generation_id=gen,
                    model_version=meta.get("model_version") or config.INSIGHTFACE_MODEL,
                )
            except SyncRejected as exc:
                res = {"status": "REJECTED", "message": str(exc)}
            if res["status"] == "APPROVED":
                with self._mutex:
                    now = self.store.get_employee(emp_uuid) or rec
                    # Có thể người dùng vừa xóa nhân viên trong lúc chờ máy chủ trả lời
                    status = Status.SYNCED if now["status"] == Status.PENDING.value else Status(now["status"])
                    self.store.save_employee(emp_uuid, eid, rec["full_name"], status, gen, res["version"])
                logger.success(f"Máy chủ đã duyệt {eid} (phiên bản {res['version']}).")
            elif res["status"] == "MERGED":
                logger.info(f"{eid} đã có trên máy chủ, dùng hồ sơ trung tâm.")
                central = self._client.employee(res["employee_uuid"])
                self.store.merge_identity(emp_uuid, res["employee_uuid"])
                self._apply_employee(central)
            elif rec["central_version"] > 0:
                # Thay khuôn mặt bị từ chối: quay về bản đang dùng trên máy chủ
                logger.warning(f"Máy chủ từ chối thay khuôn mặt {eid}: {res['message']}")
                errors.append(f"{eid}: {res['message']}")
                self._apply_employee(self._client.employee(emp_uuid), reason=res["message"])
            else:
                logger.warning(f"Máy chủ từ chối đăng ký {eid}: {res['message']}")
                self._vectors.lock_employee(eid, emp_uuid)
                self.store.save_employee(
                    emp_uuid, eid, rec["full_name"], Status.REJECTED, gen, 0, reason=res["message"]
                )
        return errors

    def request_disable(self, employee_id: str) -> bool:
        """Ghi nhận việc xóa nhân viên ở máy này để vô hiệu hóa trên mọi máy."""
        with self._mutex:
            meta = self._vectors.get_employee_meta(employee_id) or {}
            rec = self.store.get_employee(meta.get("employee_uuid") or "")
            if rec is None or rec["status"] == Status.REJECTED.value:
                return False
            self._mark(rec, Status.DISABLE_PENDING)
        return True

    def _push_disables(self) -> list:
        errors = []
        for rec in self.store.employees(Status.DISABLE_PENDING):
            emp_uuid = rec["employee_uuid"]
            try:
                self._client.disable(emp_uuid, str(uuid.uuid5(uuid.UUID(emp_uuid), "disable")))
            except SyncRejected as exc:
                if exc.code == "EMPLOYEE_NOT_FOUND":  # chưa từng lên máy chủ
                    self._remove_local(rec["employee_id"], emp_uuid)
                    self.store.delete_employee(emp_uuid)
                    continue
                logger.warning(f"Không vô hiệu hóa được {rec['employee_id']}: {exc}. Khôi phục từ máy chủ.")
                errors.append(f"{rec['employee_id']}: {exc}")
                self._apply_employee(self._client.employee(emp_uuid), reason=str(exc))
                continue
            self._remove_local(rec["employee_id"], emp_uuid)
            self._mark(rec, Status.DISABLED)
        return errors

    def _push_attendance(self) -> None:
        while True:
            batch = self.store.pending_events(self.EVENT_BATCH)
            if not batch:
                return
            ready = []
            for ev in batch:
                if not ev["employee_uuid"]:
                    meta = self._vectors.get_employee_meta(ev["employee_id"]) or {}
                    if not meta.get("employee_uuid"):
                        self.store.reject_event(ev["event_id"], "UNKNOWN_EMPLOYEE")
                        continue
                    ev["employee_uuid"] = meta["employee_uuid"]
                    self.store.set_event_uuid(ev["event_id"], ev["employee_uuid"])
                ready.append({k: ev[k] for k in ("event_id", "employee_uuid", "event_type", "occurred_at")})
            if not ready:
                continue
            results = self._client.upload_attendance(ready)
            self.store.complete_events(
                r["event_id"] for r in results if r["status"] in ("ACCEPTED", "ALREADY_RECEIVED")
            )
            for r in results:
                if r["status"] == "REJECTED":
                    logger.warning(f"Máy chủ từ chối sự kiện {r['event_id']}: {r['reason_code']}")
                    self.store.reject_event(r["event_id"], r["reason_code"])
            if len(results) < len(ready):
                raise SyncError("Máy chủ trả lời thiếu kết quả cho lô chấm công.")

    # ------------------------------------------------------------------ nhận về
    def _pull(self) -> int:
        """Áp dụng thay đổi theo đúng thứ tự; con trỏ chỉ tiến sau khi từng thay đổi đã ghi xong."""
        applied = 0
        while True:
            page = self._client.changes(self.cursor)
            for change in page["changes"]:
                handler = self._pull_employee if change["type"] == "employee" else self.store.apply_session
                if not handler(change["data"]):
                    return applied  # máy này vừa có dữ liệu mới chưa gửi, vòng sau gửi trước rồi nhận tiếp
                self.store.set_state("cursor", change["seq"])
                applied += 1
            if not page["has_more"]:
                return applied

    def _pull_employee(self, data: Dict[str, Any]) -> bool:
        with self._mutex:
            if self.store.has_pending_registration(data["employee_uuid"], data["employee_id"]):
                return False
            self._apply_employee(data)
        return True

    def _apply_employee(self, data: Dict[str, Any], reason: str = "") -> None:
        emp_uuid, eid = data["employee_uuid"], data["employee_id"]
        if data["status"] == "DISABLED":
            self._remove_local(eid, emp_uuid)
            status = Status.DISABLED
        else:
            self._vectors.apply_central_employee(
                eid, emp_uuid, data["full_name"], data["generation_id"], decode_embeddings(data["embeddings"])
            )
            status = Status.SYNCED
        self.store.save_employee(
            emp_uuid, eid, data["full_name"], status, data["generation_id"], data["version"], reason=reason
        )

    def _remove_local(self, employee_id: str, employee_uuid: str) -> None:
        if self._vectors.remove_central_employee(employee_id, employee_uuid):
            self._on_removed(employee_id)

    def _mark(self, rec: Dict[str, Any], status: Status) -> None:
        self.store.save_employee(
            rec["employee_uuid"], rec["employee_id"], rec["full_name"], status, rec["generation_id"],
            rec["central_version"],
        )

    # ------------------------------------------------------------------ theo dõi
    def central_overview(self) -> Dict[str, Any]:
        return self._client.overview()

    def close(self) -> None:
        self._client.close()
