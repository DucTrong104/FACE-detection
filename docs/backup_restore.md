# Sao lưu và khôi phục (Backup & Restore)

Hệ thống OLPAI lưu dữ liệu ở **hai nơi độc lập**:

1. **SQLite (`data/attendance.db`)** — lịch sử chấm công Check In / Check Out.
2. **Qdrant** — vector embedding khuôn mặt nhân viên (`qdrant_storage/` ở chế độ `local`, hoặc Docker volume `olpai_qdrant_data` ở chế độ `server`).

> **Khuyến nghị:** Luôn sao lưu **cả hai** cùng thời điểm trước khi nâng cấp phiên bản hoặc đổi model.

---

## 1. Sao lưu & khôi phục SQLite (`core/backup.py`)

Script `core/backup.py` sử dụng `sqlite3.Connection.backup()` (an toàn khi DB đang mở), kiểm tra `PRAGMA integrity_check` và khôi phục qua file tạm + `os.replace()`.

### Sao lưu
```cmd
python core/backup.py --backup
```
File sao lưu được lưu vào `backups/attendance_YYYYMMDD_HHMMSS.db`.

### Khôi phục
Đóng ứng dụng trước khi khôi phục, sau đó chạy:
```cmd
python core/backup.py --restore backups/attendance_20261226_120000.db --confirm
```

---

## 2. Sao lưu & khôi phục Qdrant (Server Mode — Docker)

> [!IMPORTANT]
> `VectorStore` dùng **2 collection** cho mỗi tên cấu hình `QDRANT_COLLECTION`:
> - `employees` — vector embedding 512 chiều
> - `employees_meta` — metadata thế hệ nhân viên (generation, UUID, trạng thái)
>
> Phải sao lưu và khôi phục **cả hai cùng lúc**. Chỉ khôi phục `employees` sẽ gây lỗi `VectorStoreMetadataError` / `GenerationInconsistencyError`.

### Tạo snapshot cho cả 2 collection
```cmd
curl -X POST http://127.0.0.1:6333/collections/employees/snapshots
curl -X POST http://127.0.0.1:6333/collections/employees_meta/snapshots
```
Mỗi lệnh trả về JSON chứa trường `"name"` — đó là `<TEN_SNAPSHOT>` dùng ở bước sau.

### Liệt kê snapshot
```cmd
curl http://127.0.0.1:6333/collections/employees/snapshots
curl http://127.0.0.1:6333/collections/employees_meta/snapshots
```

### Tải snapshot về máy (lưu ngoài container)
```cmd
mkdir backups
curl http://127.0.0.1:6333/collections/employees/snapshots/<TEN_SNAPSHOT_VECTOR> -o backups/<TEN_SNAPSHOT_VECTOR>
curl http://127.0.0.1:6333/collections/employees_meta/snapshots/<TEN_SNAPSHOT_META> -o backups/<TEN_SNAPSHOT_META>
```

### Khôi phục snapshot (upload từ máy vào container)
Đóng ứng dụng Python trước, đảm bảo container đang chạy (`http://127.0.0.1:6333/readyz`), rồi chạy:
```cmd
curl -X POST "http://127.0.0.1:6333/collections/employees/snapshots/upload?priority=snapshot" -F "snapshot=@backups/<TEN_SNAPSHOT_VECTOR>"
curl -X POST "http://127.0.0.1:6333/collections/employees_meta/snapshots/upload?priority=snapshot" -F "snapshot=@backups/<TEN_SNAPSHOT_META>"
```
Kiểm tra lại:
```cmd
python scripts/register_employee.py --list
```

### Sao lưu toàn bộ volume Docker (offline, khi đã dừng container)
Cách này sao lưu mọi collection một lần, phù hợp trước khi nâng cấp phiên bản Qdrant:
```cmd
docker compose -f deployment/docker-compose.yml down
docker run --rm -v olpai_qdrant_data:/data -v "%cd%\backups":/backup alpine tar czf /backup/qdrant_data_backup.tar.gz -C /data .
docker compose -f deployment/docker-compose.yml up -d
```

### Khôi phục toàn bộ volume Docker
```cmd
docker compose -f deployment/docker-compose.yml down
docker run --rm -v olpai_qdrant_data:/data -v "%cd%\backups":/backup alpine sh -c "rm -rf /data/* && tar xzf /backup/qdrant_data_backup.tar.gz -C /data"
docker compose -f deployment/docker-compose.yml up -d
```

> [!WARNING]
> Snapshot/volume chỉ khôi phục được trên **cùng phiên bản Qdrant** hoặc phiên bản minor kế tiếp. Ghi lại `QDRANT_IMAGE_TAG` (hiện tại `v1.20.1`) cùng file backup.

---

## 3. Sao lưu Qdrant (Local Mode)

1. Đóng toàn bộ ứng dụng Python đang mở (để nhả khóa `qdrant_storage/.lock`).
2. Copy nguyên thư mục `qdrant_storage/` sang nơi lưu trữ backup an toàn.
3. Không bao giờ commit thư mục `data/`, `backups/`, hoặc `qdrant_storage/` lên Git.
