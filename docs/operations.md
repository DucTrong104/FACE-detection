# Hướng dẫn vận hành (OLPAI)

## 1. Khởi động hàng ngày

Nếu dùng **Qdrant Docker (`QDRANT_MODE=server`)**:

```cmd
docker compose -f deployment/docker-compose.yml up -d
docker compose -f deployment/docker-compose.yml ps
```

Sau đó bật ứng dụng Desktop v2.0 (**PySide6 — Admin + Kiosk Camera**):

```cmd
.venv\Scripts\activate
python start.py --check
python -m ui.app
```

Các lệnh CLI & launcher phụ trợ (`start.py`):

```cmd
python start.py                 :: Mở menu gọn legacy (Tkinter)
python start.py --list          :: Xem danh sách nhân viên đã đăng ký
python start.py --register      :: Đăng ký nhân viên qua camera
python start.py --attendance    :: Xem bảng chấm công hôm nay (GMT+7)
python start.py --dashboard     :: Mở giao diện quản trị legacy (Tkinter)
python start.py --visualize     :: Trực quan hóa embedding 512 chiều
```

## 2. Giám sát & Log

- **Log ứng dụng:** lưu tại `logs/` (tự động xoay vòng theo ngày, giữ 7 ngày).
- **Qdrant Dashboard (khi chạy Docker):** `http://127.0.0.1:6333/dashboard`.
- **Qdrant readiness check:** `http://127.0.0.1:6333/readyz`.
- **Log Qdrant container:**
  ```cmd
  docker compose -f deployment/docker-compose.yml logs -f qdrant
  ```

## 3. Chạy kiểm thử tự động

```cmd
:: Chạy unit test & failure-mode test (bỏ qua server test nếu Qdrant chưa chạy)
python -m pytest tests -v

:: Chạy riêng integration test với Qdrant Docker
set QDRANT_TEST_HOST=127.0.0.1
set QDRANT_TEST_PORT=6333
python -m pytest tests/test_qdrant_server_integration.py -v
```

> Lưu ý: `tests/test_phase3_kiosk.py` và `tests/test_ui_smoke.py` yêu cầu `PySide6` (`requirements-ui.txt` hoặc `requirements-dev.txt`).

## 4. Xử lý sự cố thường gặp

| Tình huống | Nguyên nhân | Cách xử lý |
| :--- | :--- | :--- |
| `VectorStoreUnavailableError` | Qdrant server chưa chạy hoặc sai host/port | Bật Docker Desktop, chạy `docker compose -f deployment/docker-compose.yml up -d`, kiểm tra `QDRANT_HOST=127.0.0.1` |
| `CollectionConfigError` | Collection lệch `size`, `distance` hoặc `model_version` | Không xóa vội — backup trước, sau đó đổi `QDRANT_COLLECTION` trong `.env` hoặc migrate |
| Camera báo `CAMERA_IN_USE` | Đang có cửa sổ/luồng khác giữ webcam | Đóng màn hình đăng ký/ứng dụng khác đang dùng camera |
| Camera báo `CAMERA_DISCONNECTED` | Cáp lỏng hoặc driver webcam lỗi | Kiểm tra kết nối USB rồi bấm kết nối lại (`reconnect`) |
| Không thấy dữ liệu sau khi đổi `local` → `server` | Hai chế độ lưu trữ độc lập | `qdrant_storage/` (local) tách riêng với volume `olpai_qdrant_data` (Docker) |
