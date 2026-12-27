"""
Đồng bộ máy này với máy chủ trung tâm từ dòng lệnh (đóng ứng dụng trước khi chạy nếu dùng Qdrant local):

    python scripts/sync_device.py               # chạy một vòng và in kết quả
    python scripts/sync_device.py --status      # chỉ xem trạng thái, không gọi mạng
    python scripts/sync_device.py --reset-server  # quên máy chủ cũ để nối sang máy chủ mới
"""

import argparse
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from application.services.sync_client import SyncError  # noqa: E402
from application.workers.sync_worker import create_sync_service  # noqa: E402
from core.attendance_db import AttendanceDB  # noqa: E402
from core.sync_store import SyncStore  # noqa: E402
from core.vector_store import VectorStore  # noqa: E402


def print_status(store: SyncStore) -> None:
    labels = {
        "synced_employees": "Nhân viên đã đồng bộ",
        "pending_registrations": "Đăng ký chờ gửi",
        "rejected_registrations": "Đăng ký bị từ chối",
        "pending_attendance": "Chấm công chờ gửi",
        "rejected_attendance": "Chấm công bị từ chối",
    }
    counts = store.counts()
    for key, label in labels.items():
        print(f"  {label:<24}: {counts[key]}")
    for e in store.employees():
        if e["reason"]:
            print(f"  ! {e['employee_id']} ({e['full_name']}): {e['reason']}")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # tránh lỗi khi chuyển hướng ra file trên Windows
    parser = argparse.ArgumentParser(description="Đồng bộ thiết bị với máy chủ trung tâm")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--status", action="store_true", help="Chỉ xem trạng thái")
    group.add_argument("--reset-server", action="store_true", help="Quên máy chủ cũ, gửi lại hồ sơ lên máy chủ mới")
    args = parser.parse_args()

    db = AttendanceDB(sync_enabled=True)
    if args.status:
        print_status(SyncStore(db))
        return 0

    vectors = VectorStore()
    service = None
    try:
        service = create_sync_service(db, vectors)
        vectors.initialize()
        if args.reset_server:
            service.reset_server()
        result = service.run_once()
        print(f"Đồng bộ xong, nhận {result['applied']} thay đổi.")
        print_status(service.store)
        return 0
    except SyncError as exc:
        print(f"Đồng bộ thất bại: {exc}", file=sys.stderr)
        return 1
    finally:
        if service is not None:
            service.close()
        vectors.close()


if __name__ == "__main__":
    sys.exit(main())
