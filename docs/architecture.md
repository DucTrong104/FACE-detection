# Kiến trúc hệ thống (OLPAI)

Hệ thống được tổ chức theo 4 tầng rõ ràng để tách biệt giao diện, điều phối, lõi AI/dữ liệu và hạ tầng:

```text
FACE-detection/
├── ui/                  # Tầng giao diện PySide6 (Admin + Kiosk + Components + Theme)
├── application/         # Tầng điều phối: ResourceContainer, Services, Controllers, Workers
├── core/                # Tầng lõi: SCRFD, ArcFace, VectorStore, AttendanceDB, Liveness, Backup
├── deployment/          # Hạ tầng Docker Compose cho Qdrant server (Phase 5)
├── evaluation/          # Đánh giá độc lập: FAR/FRR/TAR/EER, chọn ngưỡng, benchmark FPS
├── scripts/             # CLI/script legacy & tiện ích (register_employee, test_camera, ...)
├── tests/               # Unit tests, integration tests, failure-mode tests
└── docs/                # Tài liệu Phase 6
```

## Luồng xử lý chính

```text
[Webcam / VideoCapture]
        │
        ▼
  CameraWorker (background thread, exclusive lease qua ResourceContainer)
        │  frame BGR gốc (không lật) → AI; frame RGB lật gương → hiển thị UI
        ▼
  RecognitionWorker
        ├── FaceDetector (SCRFD) → bounding boxes + 5 landmarks
        ├── FaceRecognizer (ArcFace) → align 112x112 + L2-normalized embedding (512-d)
        ├── VectorStore (Qdrant local/server/memory) → match_with_status() (1 query)
        ├── Priority Zone (40% x 55%) + hysteresis + grace frames
        └── LivenessChallenge (2 lần quay đầu ngẫu nhiên, timeout 8s/bước) + AntiSpoofDetector (MiniFASNet)
        │
        ▼
  KioskController / AdminController
        └── AttendanceService / EmployeeService / ReportService / SystemService
                ├── SQLite (AttendanceDB)
                └── Qdrant (VectorStore)
```

## Nguyên tắc thiết kế quan trọng

1. **Quản lý tài nguyên tập trung (`ResourceContainer`):** Cấp quyền sở hữu camera độc quyền (`acquire_camera` / `release_camera`) và dùng chung `pipeline` / `AttendanceDB`, đảm bảo đóng an toàn khi dừng.
2. **Bảo vệ dữ liệu Qdrant:** Không bao giờ tự xóa collection khi gặp lỗi đọc; kiểm tra `unnamed vector`, `size`, `distance`, và `model_version` trước khi sử dụng.
3. **Phân tách lỗi hạ tầng và `NO_MATCH`:** Lỗi mất kết nối Qdrant được ném thành `VectorStoreUnavailableError` (không âm thầm coi là người lạ).
4. **Mặc định an toàn cho dữ liệu sinh trắc học:** `SAVE_ENROLLMENT_IMAGES=false`; cổng Qdrant Docker chỉ bind `127.0.0.1`.
