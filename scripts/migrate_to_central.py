"""
Chuyển dữ liệu đang có của máy này (khuôn mặt + lịch sử chấm công) lên máy chủ trung tâm.

    python scripts/migrate_to_central.py            # chỉ kiểm tra, không thay đổi gì
    python scripts/migrate_to_central.py --apply    # sao lưu rồi chuyển thật

Chạy lại nhiều lần vẫn an toàn: phần đã chuyển không bị gửi trùng. Đóng ứng dụng trước khi chạy.
"""

import argparse
import sys
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from application.services.sync_client import SyncError  # noqa: E402
from application.services.sync_service import SyncService  # noqa: E402
from application.workers.sync_worker import create_sync_service  # noqa: E402
from core.attendance_db import AttendanceDB, _parse_db_time  # noqa: E402
from core.backup import backup_sqlite  # noqa: E402
from core.config import config  # noqa: E402
from core.sync_store import SyncStore  # noqa: E402
from core.vector_store import VectorStore  # noqa: E402


def parse_history_row(row: Dict[str, Any]) -> Tuple[Any, Any]:
    """(giờ vào, giờ ra) của một dòng cũ; giờ ra là None nếu phiên còn mở hoặc tự đóng do quên check-out."""
    check_in = _parse_db_time(row["check_in"], row["date"])
    out = row["check_out"]
    if not out or out == "unknown" or "quên check-out" in (row["note"] or ""):
        return check_in, None
    check_out = _parse_db_time(out, row["date"])
    if check_out < check_in:
        check_out += timedelta(days=1)
    return check_in, check_out


def migrate(db: AttendanceDB, vectors: VectorStore, service: SyncService) -> Dict[str, Any]:
    """Chuyển thật. Nhân viên trước, để chấm công có định danh trung tâm."""
    store = service.store
    first = service.run_once()
    uuids = {
        m["employee_id"]: m["employee_uuid"] for m in vectors.get_all_employee_meta()
        if m.get("employee_uuid") and (store.get_employee(m["employee_uuid"]) or {}).get("status") == "synced"
    }
    skipped: Counter = Counter()
    moved = 0
    for row in store.history_to_migrate():
        emp_uuid = uuids.get(row["employee_id"])
        if emp_uuid is None:
            skipped[row["employee_id"]] += 1
            continue
        store.enqueue_history(row, emp_uuid, *parse_history_row(row))
        moved += 1
    last = service.run_once()
    return {"moved": moved, "skipped": dict(skipped), "errors": first["errors"] + last["errors"], **store.counts()}


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # tránh lỗi khi chuyển hướng ra file trên Windows
    parser = argparse.ArgumentParser(description="Chuyển dữ liệu cũ lên máy chủ trung tâm")
    parser.add_argument("--apply", action="store_true", help="Thực hiện thật (mặc định chỉ kiểm tra)")
    parser.add_argument("--ignore-duplicates", action="store_true", help="Vẫn chuyển dù có khuôn mặt trùng")
    args = parser.parse_args()

    db = AttendanceDB(sync_enabled=True)
    vectors = VectorStore()
    service = None
    try:
        vectors.initialize()
        employees = vectors.get_all_employees()
        history = SyncStore(db).history_to_migrate()
        known = {e["employee_id"] for e in employees}
        orphans = sorted({r["employee_id"] for r in history} - known)
        print(f"Nhân viên có khuôn mặt : {len(employees)}")
        print(f"Dòng chấm công chưa gửi: {len(history)}")
        if orphans:
            print(f"  Không gửi được chấm công của {', '.join(orphans)} vì không còn khuôn mặt ở máy này.")

        pairs: List[Dict[str, Any]] = vectors.find_duplicate_employees()
        for p in pairs:
            print(
                f"  ! {p['employee_id_1']} và {p['employee_id_2']} có vẻ là cùng một người "
                f"(giống {p['similarity']:.0%}); máy chủ chỉ nhận một mã."
            )
        if not args.apply:
            print("\nMới kiểm tra, chưa thay đổi gì. Thêm --apply để chuyển thật.")
            return 0
        if pairs and not args.ignore_duplicates:
            print("\nHãy xóa mã thừa trước (python start.py --delete <MÃ>), hoặc thêm --ignore-duplicates.")
            return 1

        service = create_sync_service(db, vectors)
        print(f"Đã sao lưu: {backup_sqlite(Path(db.db_path), Path(config.BACKUPS_DIR))}")
        res = migrate(db, vectors, service)
        print(f"Đã chuyển {res['synced_employees']} nhân viên và {res['moved']} dòng chấm công.")
        for eid, n in res["skipped"].items():
            print(f"  Giữ lại ở máy này {n} dòng của {eid} (nhân viên không có trên máy chủ).")
        for e in service.store.employees():
            if e["status"] == "rejected":
                print(f"  ! {e['employee_id']}: {e['reason']}")
        if res["pending_attendance"] or res["rejected_attendance"]:
            print(f"  Còn chờ {res['pending_attendance']}, bị từ chối {res['rejected_attendance']} sự kiện.")
            return 1
        return 0
    except SyncError as exc:
        print(f"Chưa chuyển xong: {exc}. Chạy lại lệnh này để tiếp tục.", file=sys.stderr)
        return 1
    finally:
        if service is not None:
            service.close()
        vectors.close()


if __name__ == "__main__":
    sys.exit(main())
