# Hệ thống Chấm công Nhận diện Khuôn mặt (V2.3.0)

Ứng dụng chấm công tự động bằng khuôn mặt theo thời gian thực trên Windows/Linux, dùng **SCRFD** (phát hiện mặt), **ArcFace `buffalo_l`** (trích xuất vector 512 chiều), **Qdrant** (lưu trữ vector), **SQLite** (dữ liệu chấm công) và giao diện desktop **PySide6**.

---

## Những điểm mới từ `v1.5.3` lên `V2.3.0`

- **Giao diện PySide6 mới:** Tách riêng màn hình **Kiosk** (vòng quét khuôn mặt trực quan, tự động chấm công) và khu vực **Quản trị** (Tổng quan, Nhân viên, Chấm công, Báo cáo CSV UTF-8 BOM, Cảnh báo, Đồng bộ, Cài đặt), có mật khẩu bảo vệ.
- **Chống giả mạo đa lớp:**
  - Quay đầu ngẫu nhiên theo hướng dẫn + **chế độ nhanh** (`LIVENESS_QUICK_SCORE=0.8`, đủ sáng & điểm thật cao chỉ cần quay 1 lần).
  - Chống giả mạo thụ động **MiniFASNet** (`MiniFASNetV1SE.onnx`, `MiniFASNetV2.onnx`).
  - Phát hiện **điện thoại / máy tính bảng / màn hình** che khuôn mặt bằng **YOLOv8n ONNX** (`SPOOF_DEVICE_ENABLED=true`).
  - Tùy chọn **chặn video quay sẵn** (`LIVENESS_GUARD=true`): yêu cầu đứng yên trước khi quay, chặn quay quá sớm và chặn trùng 2 mặt cùng một người.
- **Nhận diện khi đeo khẩu trang & ánh sáng yếu:** Tự sinh mẫu đeo khẩu trang khi đăng ký (`ENROLL_MASK_SAMPLES=true`), tự tăng sáng CLAHE (`LOW_LIGHT_ENHANCE_ENABLED=true`), đèn bù sáng màn hình và cảnh báo khi quá tối.
- **Trang Cảnh báo kèm ảnh:** Tự gắn cờ và lưu ảnh chụp các lượt nghi giả mạo, thất bại nhiều lần hoặc người lạ thử nhiều lần (`ALERTS_ENABLED=true`).
- **Đồng bộ đa máy với máy chủ trung tâm:** Hỗ trợ nhiều máy Kiosk dùng chung danh sách nhân viên và lịch sử chấm công qua `central/` (PostgreSQL + Qdrant), tự lưu hàng đợi khi mất mạng và đẩy bù khi có mạng lại.
- **Tài liệu & kiểm thử:** Bộ test tự động mở rộng lên hơn 300 test case cùng tài liệu nghiệm thu tại `docs/testcase_v2.1.0.md`.

---

## Cài đặt nhanh (Windows)

Yêu cầu **Python 3.11 hoặc 3.12**:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-ui.txt
```

*(Tùy chọn tăng tốc GPU trên Windows với AMD/Intel/NVIDIA qua DirectML: `pip install -r requirements-directml.txt`)*

Tải các model chống giả mạo và phát hiện thiết bị:

```powershell
python scripts/download_antispoof.py
python scripts/download_device_detector.py
```

Tạo file cấu hình từ mẫu:

```powershell
copy .env.example .env
```

---

## Chạy ứng dụng

```powershell
python -m ui.app
```

- Lần đầu mở, ứng dụng yêu cầu đặt **mật khẩu quản trị**.
- Nếu bật đồng bộ máy chủ trung tâm (`SYNC_ENABLED=true` trong `.env`), kiểm tra kết nối trước bằng:

```powershell
python scripts/sync_device.py
```

---

## Biến cấu hình chính (`.env`)

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `SIMILARITY_THRESHOLD` | `0.5` | Ngưỡng nhận diện khuôn mặt (`0.45`–`0.50` phù hợp cho ~100 NV) |
| `AMBIGUITY_GAP` | `0.05` | Chênh lệch tối thiểu giữa top 1 và top 2 |
| `DET_SIZE` | `320` | Kích thước ảnh đầu vào SCRFD (`480`/`640` nếu đứng xa) |
| `AUTO_ATTENDANCE` | `true` | Tự động chấm công sau khi xác thực |
| `ATTENDANCE_COOLDOWN_SEC` | `300` | Thời gian chống chấm trùng (giây) |
| `LIVENESS_STEPS` | `2` | Số bước quay đầu tối đa |
| `LIVENESS_QUICK_SCORE` | `0.8` | Điểm người thật đủ cao để chỉ quay 1 lần (`0` = luôn quay đủ) |
| `LIVENESS_GUARD` | `false` | `true` để bật chế độ chặn video quay sẵn chặt hơn |
| `ANTISPOOF_ENABLED` | `true` | Bật/tắt MiniFASNet |
| `SPOOF_DEVICE_ENABLED` | `true` | Bật/tắt phát hiện điện thoại/màn hình che mặt |
| `ALERTS_ENABLED` | `true` | Gắn cờ và lưu ảnh cảnh báo vào `data/alerts/` |
| `SYNC_ENABLED` | `false` | Bật đồng bộ với máy chủ trung tâm |

---

## Kiểm thử

```powershell
python -m pytest tests -q
```

Xem chi tiết kịch bản kiểm thử thủ công & tiêu chí đạt tại `docs/testcase_v2.1.0.md` và hướng dẫn đồng bộ nhiều máy tại `docs/central_sync.md`.
