# OLPAI – Face Recognition Attendance System

Hệ thống chấm công sử dụng công nghệ nhận diện khuôn mặt, xây dựng bằng Python, InsightFace, ONNX Runtime và Qdrant. OLPAI hỗ trợ đăng ký nhân viên, nhận diện khuôn mặt qua camera, ghi nhận chấm công và quản lý lịch sử thông qua giao diện quản trị.

**Repository:** https://github.com/DucTrong104/FACE-detection

**Current version:** `v1.5.0`

---

## 1. Giới thiệu

OLPAI được phát triển nhằm xây dựng một hệ thống chấm công tự động dựa trên nhận diện khuôn mặt.

Các chức năng chính:

- Phát hiện khuôn mặt từ camera.
- Trích xuất đặc trưng khuôn mặt (Face Embedding).
- Nhận diện nhân viên bằng so khớp vector.
- Đăng ký và quản lý dữ liệu khuôn mặt nhân viên.
- Ghi nhận CHECK_IN và CHECK_OUT.
- Hỗ trợ kiểm tra Liveness ở mức demonstration.
- Quản lý lịch sử chấm công qua Admin Dashboard.
- Xuất báo cáo CSV.
- Sao lưu và khôi phục SQLite.
- Logging và giám sát tài nguyên hệ thống.

## 2. Công nghệ sử dụng

| Thành phần | Công nghệ |
|---|---|
| Programming Language | Python 3.12 |
| Face Detection | InsightFace – SCRFD |
| Face Recognition | InsightFace – ArcFace |
| Model Runtime | ONNX Runtime |
| GPU Acceleration | DirectML |
| Vector Database | Qdrant |
| Relational Database | SQLite |
| GUI | OpenCV, Tkinter, Pillow |
| Testing | Python unittest |
| Version Control | Git, GitHub |

### AI Models

OLPAI sử dụng các model thuộc bộ InsightFace `buffalo_l`:

| Model | Chức năng |
|---|---|
| `det_10g.onnx` | Phát hiện khuôn mặt và facial landmarks |
| `w600k_r50.onnx` | Trích xuất face embedding 512 chiều |
| `1k3d68.onnx` | Hỗ trợ ước lượng landmark 3D |
| `2d106det.onnx` | Phát hiện 106 facial landmarks |
| `genderage.onnx` | Ước lượng giới tính và độ tuổi |

Các model bổ trợ có thể không được sử dụng trong luồng xử lý chính.

**Lưu ý:** Cần kiểm tra điều khoản giấy phép của InsightFace và các model pretrained trước khi triển khai thương mại.

## 3. Kiến trúc hệ thống

```text
                    CAMERA INPUT
                         |
                         v
                  FACE DETECTION
                      SCRFD
                         |
                         v
                 FACE ALIGNMENT
                         |
                         v
                FEATURE EXTRACTION
                      ArcFace
                         |
                         v
                 FACE EMBEDDING
                     512-D
                         |
                         v
                FACE RECOGNITION
                  Qdrant Search
                         |
              +----------+----------+
              |                     |
          Recognized            Unknown
              |
              v
         LIVENESS CHECK
              |
              v
        ATTENDANCE LOGIC
          CHECK_IN/OUT
              |
         +----+----+
         |         |
         v         v
       SQLite    ADMIN DASHBOARD
                    |
                    v
               CSV REPORTS
```

### Các thành phần chính

| Thành phần | Trách nhiệm |
|---|---|
| Face Detection | Phát hiện và xác định vị trí khuôn mặt |
| Face Alignment | Căn chỉnh khuôn mặt trước khi trích xuất đặc trưng |
| Face Recognition | So khớp embedding để xác định nhân viên |
| Qdrant | Lưu trữ và tìm kiếm vector khuôn mặt |
| Attendance Logic | Xử lý nghiệp vụ chấm công |
| SQLite | Lưu lịch sử chấm công |
| Liveness | Thực hiện challenge kiểm tra sự hiện diện |
| Admin Dashboard | Tra cứu, thống kê và xuất báo cáo |
| Logging | Ghi nhận hoạt động và lỗi |
| Backup | Sao lưu và khôi phục dữ liệu SQLite |

## 4. Cấu trúc dự án

```text
FACE-detection/
│
├── core/
│   ├── backup.py
│   ├── logging_config.py
│   ├── resource_monitor.py
│   ├── attendance_db.py
│   ├── liveness.py
│   └── ...
│
├── scripts/
│   ├── register_employee.py
│   ├── admin_dashboard.py
│   ├── test_camera.py
│   └── ...
│
├── evaluation/
│   └── ...
│
├── data/
│   └── attendance.db
│
├── models/
│   └── ...
│
├── qdrant_storage/
│
├── start.py
├── README.md
└── .gitignore
```

*Lưu ý: Đây là cấu trúc khái quát; một số thư mục chứa dữ liệu và model được tạo trong quá trình thiết lập hoặc vận hành. Các model và dữ liệu runtime không được quản lý trực tiếp trong Git.*

## 5. Yêu cầu hệ thống

- Windows 10/11.
- Python 3.12.
- Webcam.
- GPU tương thích DirectML nếu muốn sử dụng GPU acceleration.
- RAM đủ để chạy model và các thành phần liên quan.
- Các model InsightFace cần thiết.

## 6. Cài đặt

### Bước 1: Clone repository

```bash
git clone https://github.com/DucTrong104/FACE-detection.git
cd FACE-detection
```

### Bước 2: Tạo môi trường Python

```powershell
py -3.12 -m venv .venv
```

Kích hoạt môi trường:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Bước 3: Cài đặt dependencies

Nếu repository có file `requirements.txt`:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Đảm bảo các package tương thích với phiên bản Python, ONNX Runtime và DirectML đang sử dụng.

### Bước 4: Chuẩn bị model

- Chuẩn bị các model InsightFace cần thiết.
- Đặt model đúng vị trí được cấu hình trong source code.
- Kiểm tra khả năng tải model và khởi tạo ONNX Runtime.

**Lưu ý:** Model files không được lưu trực tiếp trong repository. Người triển khai cần chuẩn bị chúng riêng.

### Bước 5: Chuẩn bị camera và dữ liệu

- Kết nối webcam.
- Đảm bảo thư mục lưu trữ dữ liệu có quyền ghi.
- Kiểm tra SQLite và Qdrant được khởi tạo đúng cách.

## 7. Sử dụng

### 7.1. Khởi chạy hệ thống chấm công

```powershell
python start.py
```

Hệ thống sẽ khởi tạo các thành phần cần thiết và sử dụng camera để nhận diện khuôn mặt.

### 7.2. Đăng ký nhân viên

```powershell
python scripts/register_employee.py
```

Thực hiện đăng ký theo hướng dẫn của chương trình.

Sau khi đăng ký, embedding của nhân viên được lưu vào Qdrant để phục vụ nhận diện.

**Không cần retrain model khi thêm nhân viên mới.**

### 7.3. Mở Admin Dashboard

```powershell
python start.py --dashboard
```

Dashboard hỗ trợ:

- Xem thống kê chấm công.
- Tìm kiếm nhân viên.
- Lọc dữ liệu theo ngày.
- Xem lịch sử CHECK_IN / CHECK_OUT.
- Phân trang kết quả.
- Xuất báo cáo CSV.

### 7.4. Sao lưu SQLite

```powershell
python core/backup.py --backup
```

### 7.5. Khôi phục SQLite

```powershell
python core/backup.py --restore backups\<backup-file>.db --confirm
```

Thay `<backup-file>.db` bằng tên file backup thực tế.

Lệnh restore yêu cầu xác nhận khi ghi đè database hiện có. Database được khôi phục qua file tạm và kiểm tra tính toàn vẹn trước khi thay thế database đích.

**Lưu ý:** Backup hiện tại tập trung vào SQLite. Qdrant Local Storage cần quy trình sao lưu riêng; dừng ứng dụng trước khi sao chép thư mục `qdrant_storage/`.

## 8. Kiểm thử

OLPAI sử dụng Python `unittest` để kiểm tra các thành phần.

Chạy toàn bộ unit tests:

```powershell
python -m unittest discover -s . -p "test_*.py" -v
```

Kết quả kiểm thử tại phiên bản v1.5.0:

| Test module | Số lượng |
|---|---:|
| test_attendance.py | 5 |
| test_dashboard.py | 5 |
| test_liveness.py | 4 |
| test_stability.py | 5 |
| test_evaluation.py | 6 |
| **Total** | **25** |

**Kết quả: 25/25 tests passed.**

Lưu ý: Unit tests không thay thế kiểm thử camera, GPU và môi trường triển khai thực tế.

## 9. Các phiên bản phát triển

| Version | Nội dung | Trạng thái |
|---|---|---|
| v1.0.0 | Core System | Released |
| v1.1.0 | Recognition Evaluation | Released |
| v1.2.0 | Basic Anti-Spoofing Demonstration | Released |
| v1.3.0 | Attendance Logic & Data Integrity | Released |
| v1.4.0 | Admin Dashboard & Reports | Released |
| v1.5.0 | Testing, Logging, Backup & Stability | Released |
| v2.0.0 | Packaging & Deployment Preparation | Planned |

### v2.0.0 – Packaging & Deployment

Định hướng phát triển tiếp theo:

- Đóng gói ứng dụng thành executable cho Windows.
- Chuẩn hóa quản lý dependencies.
- Tổ chức model và dữ liệu runtime.
- Chuẩn hóa cấu hình hệ thống.
- Hoàn thiện quy trình cài đặt và khởi chạy.
- Kiểm thử trên máy Windows chưa cài Python.
- Hoàn thiện tài liệu triển khai và vận hành.

## 10. Các giới hạn hiện tại

OLPAI hiện vẫn đang trong giai đoạn phát triển và hoàn thiện.

1. **Recognition Threshold:** Ngưỡng similarity hiện tại chưa được hiệu chỉnh đầy đủ trên tập validation/test độc lập.
2. **Liveness Detection:** Cơ chế hiện tại ở mức demonstration, chưa đủ cơ sở để khẳng định khả năng chống giả mạo trong môi trường production.
3. **Camera Testing:** Chưa hoàn tất kiểm thử tải dài hạn trên nhiều loại camera và điều kiện ánh sáng.
4. **Qdrant Backup:** Chưa tích hợp quy trình backup/restore tự động cho Qdrant Local Storage.
5. **Deployment:** Chưa hoàn thiện đóng gói và kiểm thử triển khai trên máy Windows sạch.

## 11. Định hướng phát triển

Mục tiêu của OLPAI là phát triển thành hệ thống chấm công khuôn mặt có khả năng triển khai thực tế.

Các hướng phát triển dài hạn:

- Nâng cao độ tin cậy của face recognition.
- Đánh giá và hiệu chỉnh threshold trên dữ liệu thực tế.
- Nâng cấp cơ chế anti-spoofing.
- Hoàn thiện quản lý nhân viên và dữ liệu.
- Tăng khả năng phục hồi và sao lưu dữ liệu.
- Đóng gói và triển khai ứng dụng độc lập trên Windows.

## 12. License

Kiểm tra giấy phép của các thư viện và model bên thứ ba trước khi phân phối hoặc sử dụng OLPAI trong môi trường thương mại.

---

**OLPAI – Face Recognition Attendance System**

Built with Python, InsightFace, ONNX Runtime, Qdrant and SQLite.
