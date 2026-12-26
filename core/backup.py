"""
OLPAI v1.5.0 — Safe SQLite Backup & Restore.

Sử dụng sqlite3.Connection.backup() API, kiểm tra PRAGMA integrity_check
và khôi phục qua file tạm + os.replace() để không làm hỏng DB hiện có.

Cách dùng:
    python core/backup.py --backup
    python core/backup.py --restore backups/attendance_20261215_000000.db --confirm
"""

import argparse
import os
import sqlite3
import sys
import tempfile
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB = BASE_DIR / "data" / "attendance.db"
DEFAULT_BACKUP_DIR = BASE_DIR / "backups"


def validate_sqlite_db(db_path: Path, required_table: str = "attendance") -> None:
    """
    Kiểm tra file có phải SQLite hợp lệ, đạt PRAGMA integrity_check
    và có bảng `required_table` hay không.
    """
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file database: {path}")

    conn = sqlite3.connect(str(path), timeout=10.0)
    try:
        row = conn.execute("PRAGMA integrity_check").fetchone()
        if not row or str(row[0]).lower() != "ok":
            raise ValueError(f"Database không đạt integrity_check: {path}")

        tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (required_table,),
        ).fetchone()
        if tbl is None:
            raise ValueError(f"Database thiếu bảng bắt buộc '{required_table}': {path}")
    except sqlite3.DatabaseError as exc:
        raise ValueError(f"File không phải SQLite hợp lệ ({path}): {exc}") from exc
    finally:
        conn.close()


def _discard_stale_wal(db_path: Path) -> None:
    """
    Dọn file -wal/-shm của database sắp bị thay thế. Nếu để lại (sau khi ứng dụng sập),
    SQLite sẽ phát lại các giao dịch cũ lên bản vừa khôi phục.
    """
    for suffix in ("-wal", "-shm"):
        side = Path(str(db_path) + suffix)
        if side.exists():
            try:
                side.unlink()
            except OSError as exc:
                raise PermissionError(
                    f"Database đang được sử dụng, hãy đóng ứng dụng trước khi khôi phục: {side}"
                ) from exc


def _checkpoint_existing(db_path: Path) -> None:
    """Gộp WAL vào file chính để database hiện tại vẫn đầy đủ nếu việc khôi phục dừng giữa chừng."""
    try:
        conn = sqlite3.connect(str(db_path), timeout=10.0)
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            conn.close()
    except sqlite3.DatabaseError:
        pass  # database hiện tại đã hỏng: vẫn cho khôi phục


def backup_sqlite(
    source_db: Path = DEFAULT_DB,
    backup_dir: Path = DEFAULT_BACKUP_DIR,
) -> Path:
    """Sao lưu SQLite database an toàn và kiểm tra tính toàn vẹn sau khi sao lưu."""
    source_path = Path(source_db)
    if not source_path.exists():
        raise FileNotFoundError(f"Không tìm thấy database nguồn: {source_path}")

    out_dir = Path(backup_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest_path = out_dir / f"{source_path.stem}_{ts}.db"

    src_conn = sqlite3.connect(str(source_path), timeout=10.0)
    dst_conn = sqlite3.connect(str(dest_path), timeout=10.0)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()

    validate_sqlite_db(dest_path)
    return dest_path


def restore_sqlite(
    backup_file: Path,
    target_db: Path = DEFAULT_DB,
    confirm: bool = False,
) -> bool:
    """
    Khôi phục SQLite database an toàn qua file tạm cùng thư mục rồi os.replace().
    Từ chối ghi đè nếu `target_db` đã tồn tại và `confirm=False`.
    """
    src_path = Path(backup_file)
    dst_path = Path(target_db)

    if not src_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file backup: {src_path}")

    if dst_path.exists() and not confirm:
        raise PermissionError(
            f"Database đích đã tồn tại ({dst_path}). "
            "Truyền confirm=True (hoặc --confirm) để xác nhận ghi đè."
        )

    validate_sqlite_db(src_path)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".restore_", suffix=".db", dir=str(dst_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        src_conn = sqlite3.connect(str(src_path), timeout=10.0)
        tmp_conn = sqlite3.connect(str(tmp_path), timeout=10.0)
        try:
            src_conn.backup(tmp_conn)
        finally:
            tmp_conn.close()
            src_conn.close()

        validate_sqlite_db(tmp_path)
        if dst_path.exists():
            _checkpoint_existing(dst_path)
        _discard_stale_wal(dst_path)
        os.replace(str(tmp_path), str(dst_path))
        return True
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="OLPAI v1.5.0 — Sao lưu & Khôi phục SQLite")
    parser.add_argument("--backup", action="store_true", help="Tạo bản sao lưu SQLite")
    parser.add_argument("--restore", type=str, help="Đường dẫn file backup để khôi phục")
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB), help="Đường dẫn file attendance.db")
    parser.add_argument("--backup-dir", type=str, default=str(DEFAULT_BACKUP_DIR), help="Thư mục lưu backup")
    parser.add_argument("--confirm", action="store_true", help="Xác nhận ghi đè database hiện có khi restore")
    args = parser.parse_args()

    try:
        if args.backup:
            out = backup_sqlite(Path(args.db), Path(args.backup_dir))
            print(f"Sao lưu thành công: {out}")
        elif args.restore:
            restore_sqlite(Path(args.restore), Path(args.db), confirm=args.confirm)
            print(f"Khôi phục thành công vào: {args.db}")
        else:
            parser.print_help()
    except (FileNotFoundError, PermissionError, ValueError, sqlite3.Error) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
