# Tài liệu bàn giao — Phase 5 & Phase 6 (OLPAI)

## 1. Phạm vi hoàn thành (Người 4 — Infra / QA / Docs)

| Hạng mục | Tệp / Thư mục | Trạng thái |
| :--- | :--- | :--- |
| Dọn vệ sinh repo | `.gitignore`, `.env.example` | Hoàn thành |
| Docker Compose Qdrant (ghim `v1.20.1` khớp `qdrant-client`, named volume, healthcheck, bind `127.0.0.1`) | `deployment/docker-compose.yml`, `deployment/.env.example`, `deployment/README.md` | Hoàn thành (container `healthy`) |
| Test tích hợp Qdrant server mode (tự skip khi không có Qdrant) | `tests/test_qdrant_server_integration.py` | Hoàn thành |
| CI GitHub Actions thêm job `qdrant-integration` | `.github/workflows/ci.yml` | Hoàn thành |
| Test tình huống lỗi bổ sung (Qdrant mất kết nối, camera auto-reconnect/read exception) | `tests/test_failure_modes.py` | Hoàn thành |
| Bộ tài liệu vận hành & bàn giao | `docs/installation.md`, `docs/architecture.md`, `docs/operations.md`, `docs/backup_restore.md`, `docs/handover.md`, `README.md` | Hoàn thành |
| Dockerfile cho backend headless | *(Chưa tạo — chờ nhóm xác nhận nhu cầu)* | Tùy chọn |

## 2. Definition of Done — Checklist kiểm chứng

- [x] `deployment/docker-compose.yml` ghim `qdrant/qdrant:v1.20.1` (cùng minor với `qdrant-client>=1.19,<1.22`), có named volume `olpai_qdrant_data`, healthcheck `/readyz`, chỉ mở cổng trên `127.0.0.1`.
- [x] `.env.example` liệt kê đầy đủ biến môi trường từ `core/config.py`, không chứa secret thật.
- [x] `.gitignore` chặn `.env`, `data/`, `backups/`, `qdrant_storage/`, `qdrant_data/`, `logs/`, `evaluation/output/`, `evaluation/dataset/`.
- [x] Server integration test tự động skip khi Qdrant không chạy offline; trên CI đặt `QDRANT_TEST_REQUIRED=1` để thiếu Qdrant là LỖI (tránh CI xanh giả); tearDown xóa cả collection `<name>_meta`.
- [x] Test lỗi bao phủ: `QDRANT_MODE=server` mất kết nối khi khởi động, `EmployeeService` khi Qdrant đứt kết nối, `CameraWorker` auto-reconnect cạn retry, `cap.read()` ném exception giữa chừng.
- [x] Chạy live `docker compose up -d` + `tests/test_qdrant_server_integration.py` trên máy local: 3/3 passed.
- [ ] Chạy thực nghiệm đánh giá `evaluation/evaluate_recognition.py` → `select_threshold.py` → `benchmark_models.py` trên tập validation/test thật và điền số liệu vào báo cáo.
- [ ] Kiểm thử phần cứng webcam thật (multi-face + liveness + mất kết nối USB).

## 3. Đạo đức dữ liệu sinh trắc học & Bản quyền

- **Dữ liệu sinh trắc học:** Ảnh khuôn mặt và vector embedding 512 chiều là dữ liệu nhạy cảm; chỉ thu thập khi có sự đồng ý rõ ràng, giữ `SAVE_ENROLLMENT_IMAGES=false` theo mặc định, và không đẩy `data/` hoặc `qdrant_storage/` lên repository công khai.
- **Model InsightFace:** Các gói pretrained (`buffalo_l`, `buffalo_s`, ...) thường chỉ cho phép sử dụng **phi thương mại / nghiên cứu học thuật**; cần kiểm tra giấy phép trước khi triển khai thương mại hoặc phân phối lại.
- **Giới hạn anti-spoofing:** Thử thách quay đầu / tiến lại gần dựa trên landmark 2D được bổ sung MiniFASNet từ v2.1.0, nhưng chưa đo APCER/BPCER trên camera thật nên không thay thế giải pháp PAD chuyên dụng (3D/IR/passive liveness).
