# Pipeline Nhận Diện Khuôn Mặt
## SCRFD + ArcFace + Qdrant

---

## Cấu trúc thư mục

```
face_recognition_pipeline/
├── core/
│   ├── config.py           # Load cấu hình từ .env
│   ├── face_detector.py    # SCRFD — phát hiện khuôn mặt
│   ├── face_recognizer.py  # ArcFace — trích xuất embedding
│   ├── vector_store.py     # Qdrant — lưu trữ và tìm kiếm vector
│   └── pipeline.py         # Kết hợp toàn bộ pipeline
├── scripts/
│   ├── register_employee.py  # Đăng ký nhân viên
│   └── test_camera.py        # Test nhận diện real-time
├── data/
│   ├── employees/            # Ảnh đăng ký nhân viên
│   └── test_images/          # Ảnh test benchmark
├── models/                   # InsightFace tự tải model về đây
├── logs/                     # Log và screenshot
├── .env                      # Cấu hình (threshold, camera...)
└── requirements.txt
```

---

## Cài đặt

### 1. Cài thư viện Python

```bash
pip install -r requirements.txt
```

> Nếu không có GPU, thay `onnxruntime-gpu` bằng `onnxruntime` trong requirements.txt
> và đặt `CTX_ID=-1` trong `.env`

### 2. Khởi động Qdrant

```bash
docker run -d -p 6333:6333 --name qdrant qdrant/qdrant
```

Truy cập dashboard: http://localhost:6333/dashboard

### 3. Cấu hình `.env`

Chỉnh sửa file `.env` theo môi trường của bạn:

```env
CTX_ID=0               # GPU (0) hoặc CPU (-1)
SIMILARITY_THRESHOLD=0.5   # Điều chỉnh sau khi test thực tế
CAMERA_SOURCE=0        # 0 = webcam mặc định
```

---

## Sử dụng

### Đăng ký nhân viên

```bash
# Chụp trực tiếp từ camera (nhấn SPACE để chụp)
python scripts/register_employee.py --mode camera --id EMP001 --name "Nguyen Van A" --samples 5

# Từ thư mục ảnh sẵn có
python scripts/register_employee.py --mode folder --id EMP001 --name "Nguyen Van A" --folder data/employees/EMP001

# Hàng loạt (cấu trúc: data/employees/EMP001_Nguyen_Van_A/)
python scripts/register_employee.py --mode batch --root data/employees

# Xem danh sách đã đăng ký
python scripts/register_employee.py --list

# Xóa nhân viên
python scripts/register_employee.py --delete --id EMP001
```

### Test nhận diện

```bash
# Camera real-time
python scripts/test_camera.py

# Ảnh tĩnh
python scripts/test_camera.py --image data/test_images/test.jpg

# Benchmark đo độ chính xác + tốc độ
python scripts/test_camera.py --benchmark --folder data/test_images

# Override threshold tạm thời
python scripts/test_camera.py --threshold 0.45
```

### Phím tắt khi chạy camera

| Phím | Chức năng |
|------|-----------|
| Q / ESC | Thoát |
| S | Lưu screenshot |
| A | Hiển thị ảnh aligned (112x112) |
| I | Toggle thông tin chi tiết |
| R | Reset thống kê |

---

## Hiệu chỉnh Threshold

Threshold mặc định là `0.5`. Cần hiệu chỉnh sau khi test thực tế:

| Similarity | Ý nghĩa |
|---|---|
| > 0.6 | Rất chắc chắn cùng người |
| 0.5 – 0.6 | Có thể là cùng người |
| 0.3 – 0.5 | Không rõ ràng |
| < 0.3 | Khác người |

**Quy trình hiệu chỉnh:**
1. Đăng ký 3–5 nhân viên với 3–5 mẫu/người
2. Chạy benchmark với tập ảnh test đã biết ground truth
3. Thử các threshold: 0.4, 0.45, 0.5, 0.55
4. Chọn threshold cho FAR và FRR cân bằng nhất với môi trường của bạn

---

## Khắc phục sự cố

**Model tải về chậm hoặc lỗi:**
```bash
# Tải thủ công model buffalo_l
python -c "from insightface.app import FaceAnalysis; FaceAnalysis(name='buffalo_l', root='./models').prepare(ctx_id=-1)"
```

**Qdrant không kết nối được:**
```bash
# Kiểm tra container đang chạy không
docker ps | grep qdrant

# Khởi động lại
docker start qdrant
```

**Không có GPU / lỗi CUDA:**
- Đặt `CTX_ID=-1` trong `.env`
- Thay `onnxruntime-gpu` bằng `onnxruntime` trong requirements.txt
