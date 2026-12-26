# OLPAI v1.1.0 — Recognition Evaluation

Module đánh giá hiệu năng nhận diện khuôn mặt (**SCRFD + ArcFace**) độc lập với hệ thống chấm công (`attendance.db`) và cơ sở dữ liệu nhân viên (`qdrant_storage`).

---

## 1. Tổ chức Dataset

Đặt ảnh đánh giá theo cấu trúc thư mục sau (mỗi người một thư mục riêng):

```text
evaluation/
└── dataset/
    ├── person_001/
    │   ├── image_01.jpg
    │   └── image_02.jpg
    └── person_002/
        ├── image_01.jpg
        └── image_02.jpg
```

**Lưu ý khi chuẩn bị dữ liệu & tách tập Validation / Test:**
- Không chỉ dùng ảnh đăng ký (enrollment) làm dữ liệu đánh giá duy nhất.
- **Tách riêng tập Validation và tập Test:**
  - Dùng **tập Validation** để khảo sát phân phối similarity và chọn ngưỡng (`SIMILARITY_THRESHOLD`) phù hợp.
  - Dùng **tập Test độc lập** (chưa từng dùng để chọn ngưỡng) để báo cáo hiệu năng cuối cùng (`FAR`, `FRR`, `TAR`, `EER`).
  - *Lưu ý:* Module `evaluation/` hiện **chưa tự động chia** tập dữ liệu; người dùng cần tự tổ chức thư mục `validation` và `test` riêng biệt và truyền đường dẫn qua `--dataset`.
- Ảnh lỗi, không có khuôn mặt, hoặc có từ 2 khuôn mặt trở lên sẽ tự động bị bỏ qua (kèm cảnh báo trong log) để tránh chọn nhầm mặt.

---

## 2. Cách chạy đánh giá

Chạy từ thư mục gốc dự án `FACE-detection/`:

```powershell
# Bước 1: Trích xuất embedding & tính cosine similarity cho các cặp genuine/impostor
python evaluation/evaluate_recognition.py --dataset evaluation/dataset --output evaluation/output/pair_similarities.csv

# Bước 2: Tính FAR, FRR, TAR, EER theo nhiều ngưỡng (thêm --unique-thresholds để dùng ngưỡng chi tiết hơn)
python evaluation/calculate_metrics.py --input evaluation/output/pair_similarities.csv --output evaluation/output/metrics_by_threshold.csv --step 0.05

# Bước 3: Phân tích phân phối similarity & vẽ biểu đồ (Distribution + ROC)
python evaluation/analyze_similarity.py --input evaluation/output/pair_similarities.csv --output-dir evaluation/output

# Bước 4 (Khuyến nghị): Chọn ngưỡng từ tập validation và báo cáo độc lập trên tập test
python evaluation/evaluate_recognition.py --dataset evaluation/dataset/validation --output evaluation/output/val_pairs.csv
python evaluation/evaluate_recognition.py --dataset evaluation/dataset/test --output evaluation/output/test_pairs.csv
python evaluation/select_threshold.py --val evaluation/output/val_pairs.csv --test evaluation/output/test_pairs.csv --criterion far --target-far 0.001

# Bước 5 (Tùy chọn): Benchmark latency / FPS giữa các gói model (buffalo_l vs buffalo_s) & CPU/GPU
python evaluation/benchmark_models.py --model buffalo_l --images evaluation/dataset/test
python evaluation/benchmark_models.py --model buffalo_s --images evaluation/dataset/test
```

---

## 3. Giải thích các chỉ số

- **FAR (False Acceptance Rate):** Tỷ lệ nhận nhầm người lạ thành người hợp lệ (`FP / tổng số cặp impostor`). FAR càng thấp càng an toàn.
- **FRR (False Rejection Rate):** Tỷ lệ từ chối nhầm đúng người (`FN / tổng số cặp genuine`). FRR càng thấp càng tiện lợi cho người dùng.
- **TAR (True Acceptance Rate):** Tỷ lệ nhận diện đúng (`TP / tổng số cặp genuine = 1 - FRR`). TAR càng gần `1.0` càng tốt.
- **EER (Equal Error Rate):** Điểm giao nhau mà tại đó `FAR ≈ FRR`. EER càng nhỏ thì mô hình phân tách genuine/impostor càng tốt.

---

## 4. Giải thích biểu đồ đầu ra

- **`similarity_distribution.png`:** Biểu đồ cột phân phối cosine similarity của nhóm **Genuine** (màu xanh lá) và **Impostor** (màu đỏ). Hai phân phối càng tách biệt (ít chồng lấn) thì hệ thống càng dễ chọn ngưỡng phân loại chính xác.
- **`roc_curve.png`:** Đường cong ROC biểu diễn mối quan hệ giữa `FAR` (trục hoành) và `TAR` (trục tung) khi thay đổi ngưỡng. Đường cong càng tiệm cận góc trên-trái (`FAR = 0, TAR = 1`) thì hiệu năng càng cao.

---

## 5. Giới hạn của đánh giá

- Kết quả phụ thuộc trực tiếp vào chất lượng, số lượng người và độ đa dạng góc mặt/ánh sáng của `evaluation/dataset`.
- Nếu dataset quá nhỏ hoặc thiếu một trong hai nhóm (genuine hoặc impostor), giá trị **EER** và đường cong **ROC** sẽ không phản ánh chính xác hiệu năng thực tế.
- Đánh giá này đo độ chính xác của mô hình trích xuất đặc trưng trên ảnh tĩnh, chưa bao gồm độ trễ camera real-time hay kiểm tra giả mạo (liveness).
