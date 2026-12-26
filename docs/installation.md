# Hướng dẫn cài đặt (OLPAI)

## 1. Yêu cầu hệ thống

- **Hệ điều hành:** Windows 10/11 (khuyến nghị cho webcam + PySide6 + DirectML)
- **Python:** 3.10–3.12
- **Docker Desktop:** (tùy chọn nhưng khuyến nghị khi chạy `QDRANT_MODE=server`)
- **RAM:** tối thiểu 8 GB
- **Webcam:** cần cho luồng Kiosk / đăng ký qua camera

## 2. Lấy mã nguồn và tạo môi trường ảo

```cmd
git clone https://github.com/DucTrong104/FACE-detection.git
cd FACE-detection
git checkout release/2.0.0

python -m venv .venv
.venv\Scripts\activate
```

## 3. Cài đặt thư viện theo nhu cầu

| Tệp | Mục đích | Lệnh cài |
| :--- | :--- | :--- |
| `requirements.txt` | Core / backend (SCRFD, ArcFace, Qdrant, OpenCV) | `pip install -r requirements.txt` |
| `requirements-ui.txt` | Core + giao diện Desktop (`PySide6`) | `pip install -r requirements-ui.txt` |
| `requirements-dev.txt` | Đầy đủ UI + `pytest` (dùng khi phát triển/kiểm thử) | `pip install -r requirements-dev.txt` |
| `requirements-docker.txt` | Headless backend (không GUI, `opencv-python-headless`) | `pip install -r requirements-docker.txt` |

> Tất cả các tệp `requirements*.txt` đã được khai báo `# -*- coding: utf-8 -*-` để tương thích trực tiếp với `pip` trên Windows CMD/PowerShell.  
> Nếu dùng GPU NVIDIA CUDA, gỡ `onnxruntime` trước rồi cài `onnxruntime-gpu` — **không cài cả hai cùng lúc**.

## 4. Cấu hình `.env`

```cmd
copy .env.example .env
```

Chỉnh các thông số chính trong `.env`:

- `QDRANT_MODE=local` (mặc định, không cần Docker) hoặc `QDRANT_MODE=server` (kết nối Qdrant Docker)
- `QDRANT_HOST=127.0.0.1`, `QDRANT_PORT=6333`
- `SIMILARITY_THRESHOLD=0.5` (nên hiệu chỉnh bằng `evaluation/select_threshold.py`)
- `SAVE_ENROLLMENT_IMAGES=false` (mặc định không lưu ảnh thô sinh trắc học)

## 5. Khởi động Qdrant bằng Docker (khi dùng `QDRANT_MODE=server`)

```cmd
docker compose -f deployment/docker-compose.yml up -d
docker compose -f deployment/docker-compose.yml ps
```

Chi tiết xem tại [deployment/README.md](../deployment/README.md).

## 6. Kiểm tra môi trường & khởi chạy giao diện v2.0

```cmd
python start.py --check
python -m ui.app
```

Lần đầu chạy nhận diện hoặc đăng ký, InsightFace sẽ tự tải gói model `buffalo_l` vào thư mục `models/`.

## Model chống giả mạo và mật khẩu quản trị (v2.1.0)

```powershell
python scripts/download_antispoof.py
python start.py --check-duplicates
python -m ui.app
```

- Lần mở đầu tiên, ứng dụng yêu cầu đặt mật khẩu quản trị, sau đó luôn mở ở màn hình Kiosk.
- Quên mật khẩu: xóa `data/config/admin_auth.json` rồi mở lại ứng dụng.
- Nếu người thật bị báo "Nghi ngờ ảnh/màn hình": tăng ánh sáng, hoặc giảm `ANTISPOOF_THRESHOLD` trong `.env`.
