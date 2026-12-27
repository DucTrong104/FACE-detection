"""
Quản trị máy chủ trung tâm:

    python -m central.cli create-device KIOSK-01 --name "Cổng chính"
    python -m central.cli create-device ADMIN-01 --admin
    python -m central.cli list-devices | revoke-device ID | rotate-token ID | rebuild-index
"""

import argparse
import sys

from central.service import KIOSK_SCOPES, SCOPES, ApiError, CentralService
from central.settings import Settings


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m central.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create-device", help="Tạo thiết bị và in token (chỉ hiện một lần)")
    create.add_argument("device_id")
    create.add_argument("--name", default="")
    create.add_argument("--admin", action="store_true", help="Thêm quyền vô hiệu hóa nhân viên và theo dõi")
    sub.add_parser("list-devices")
    for name in ("revoke-device", "rotate-token"):
        sub.add_parser(name).add_argument("device_id")
    sub.add_parser("rebuild-index", help="Dựng lại chỉ mục Qdrant từ PostgreSQL")
    args = parser.parse_args(argv)

    svc = CentralService(Settings())
    try:
        svc.start()
        if args.command == "create-device":
            token = svc.create_device(args.device_id, args.name, SCOPES if args.admin else KIOSK_SCOPES)
            print(f"SYNC_DEVICE_TOKEN={token}")
            print("Lưu ngay dòng trên vào .env của máy đó. Token sẽ không hiện lại.", file=sys.stderr)
        elif args.command == "rotate-token":
            print(f"SYNC_DEVICE_TOKEN={svc.rotate_token(args.device_id)}")
        elif args.command == "revoke-device":
            svc.revoke_device(args.device_id)
            print(f"Đã thu hồi {args.device_id}.")
        elif args.command == "rebuild-index":
            print(f"Đã dựng lại {svc.rebuild_index()} nhân viên.")
        else:
            for d in svc.overview()["devices"]:
                state = "hoạt động" if d["is_active"] else "đã thu hồi"
                print(f"{d['device_id']:<20} {state:<12} chậm {d['behind']:<5} thấy lần cuối {d['last_seen_at']}")
        return 0
    except ApiError as exc:
        print(f"Lỗi: {exc.message}", file=sys.stderr)
        return 1
    finally:
        svc.stop()


if __name__ == "__main__":
    sys.exit(main())
