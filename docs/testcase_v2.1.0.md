# Bộ test case — Hệ thống chấm công nhận diện khuôn mặt v2.1.0

Áp dụng cho nhánh `release/2.1.0` (commit `cf92593`). Các ngưỡng trong tài liệu lấy từ giá trị mặc định trong `core/config.py`. Nếu `.env` đặt khác thì tính theo giá trị trong `.env`.

---

## 0. Quy ước chung

### 0.1 Khi nào một test case được PASS

Một test case **PASS** khi thỏa **cả 4 điều kiện**:

| # | Điều kiện | Cách chứng minh |
|---|---|---|
| 1 | Kết quả thực tế **trùng khớp hoàn toàn** cột "Pass khi" | Ảnh chụp màn hình / quay màn hình |
| 2 | Không có lỗi ngoài dự kiến (crash, treo UI > 3 giây, traceback đỏ) | File log trong `logs/` không có dòng `ERROR` / `CRITICAL` lạ |
| 3 | Dữ liệu lưu đúng (SQLite / Qdrant / máy chủ trung tâm) | Mở trang Chấm công, Nhân viên hoặc truy vấn DB |
| 4 | Lặp lại được: chạy lại **3 lần** cho cùng kết quả (với case thủ công có camera) | Ghi kết quả cả 3 lần vào cột "Ghi chú" |

- **FAIL**: sai ít nhất 1 điều kiện ở trên.
- **BLOCKED**: không chạy được vì thiếu điều kiện tiên quyết (không có camera, máy chủ tắt, thiếu model…).
- **N/A**: không áp dụng cho cấu hình đang test (ví dụ case đồng bộ khi `SYNC_ENABLED=false`).

### 0.2 Mức độ ưu tiên

| Mức | Ý nghĩa | Yêu cầu trước khi phát hành |
|---|---|---|
| **P0** | Chặn phát hành: sai là chấm công sai hoặc lọt giả mạo | 100% PASS |
| **P1** | Chức năng chính | ≥ 95% PASS, không còn lỗi mức nghiêm trọng |
| **P2** | Phụ, giao diện, trải nghiệm | Ghi nhận lỗi, có thể sửa ở bản sau |

### 0.3 Loại test

- **AUTO**: đã có trong `tests/` → chạy `python -m pytest tests -q`. PASS khi pytest báo `passed` và **0 failed, 0 error**.
- **MANUAL**: người test làm trực tiếp trước camera / trên giao diện.

### 0.4 Môi trường và dữ liệu chuẩn bị

| Hạng mục | Giá trị |
|---|---|
| Máy | Windows 10/11, webcam 720p, có thể có GPU (DirectML/CUDA) |
| Python | 3.11 hoặc 3.12, venv riêng |
| Model | `buffalo_l`, `MiniFASNetV1SE.onnx`, `MiniFASNetV2.onnx`, `yolov8n.onnx` |
| Người test | Tối thiểu 3 người thật: A, B, C (C **chưa** đăng ký) |
| Đạo cụ giả mạo | Ảnh in A4 của A, ảnh A trên điện thoại, video A quay đầu trái/phải, máy tính bảng, laptop |
| Điều kiện sáng | Sáng bình thường (~300 lux), tối nhẹ, rất tối, ngược sáng |
| Phụ kiện | Khẩu trang y tế, kính cận, kính râm, mũ |

### 0.5 Mẫu ghi kết quả

| ID | Lần 1 | Lần 2 | Lần 3 | Kết quả | Bằng chứng | Người test | Ngày |
|---|---|---|---|---|---|---|---|
| ENR-01 | ✔ | ✔ | ✔ | PASS | `evidence/ENR-01.png` | | |

---

## 1. Khởi động và cấu hình (ENV)

| ID | Ưu tiên | Loại | Tình huống | Các bước | Pass khi |
|---|---|---|---|---|---|
| ENV-01 | P0 | MANUAL | Khởi động lần đầu | Xóa `data/`, chạy `python -m ui.app` | Hiện màn hình đặt mật khẩu quản trị, không crash |
| ENV-02 | P0 | MANUAL | Khởi động lần sau | Chạy lại ứng dụng | Không hỏi đặt mật khẩu lại; vào thẳng giao diện chính |
| ENV-03 | P1 | MANUAL | Thiếu model nhận diện | Đặt `MODEL_DIR` sai thư mục | Ứng dụng báo lỗi rõ ràng bằng tiếng Việt hoặc tự tải model; không treo |
| ENV-04 | P1 | AUTO | Thiếu model chống giả mạo thiết bị | Xóa `yolov8n.onnx` | Bộ phát hiện thiết bị báo "không khả dụng", phần còn lại vẫn chạy (`test_missing_model_is_unavailable_not_crash`) |
| ENV-05 | P1 | MANUAL | Chọn GPU | Máy có GPU | Trang Cài đặt hiện Execution Provider là `Dml` hoặc `CUDA` |
| ENV-06 | P1 | MANUAL | Không có GPU | Máy chỉ có CPU | Execution Provider là `CPU`, vẫn nhận diện được |
| ENV-07 | P2 | MANUAL | Biến `.env` sai kiểu | Đặt `DET_SIZE=abc` | Báo lỗi cấu hình có tên biến, không crash âm thầm |
| ENV-08 | P1 | MANUAL | Thông số trang Cài đặt | Mở Cài đặt | Hiện đúng: `buffalo_l`, Embedding 512, Similarity 0.5, Gap 0.05, Top-K 5, Det size 320, Det threshold 0.5 |
| ENV-09 | P2 | MANUAL | Đóng ứng dụng | Bấm X | Camera tắt, tiến trình Python thoát hẳn trong ≤ 5 giây |
| ENV-10 | P1 | AUTO | Smoke test giao diện | `pytest tests/test_ui_smoke.py` | 1 passed |

---

## 2. Camera (CAM)

| ID | Ưu tiên | Loại | Tình huống | Các bước | Pass khi |
|---|---|---|---|---|---|
| CAM-01 | P0 | MANUAL | Mở camera bình thường | Vào màn hình Kiosk | Có hình trong ≤ 3 giây, không giật |
| CAM-02 | P1 | MANUAL | Camera bị app khác chiếm | Mở Zoom/Teams dùng camera rồi mở Kiosk | Hiện thông báo không mở được camera; không crash |
| CAM-03 | P1 | MANUAL | Rút camera khi đang chạy | Rút USB webcam | Hiện trạng thái mất camera; cắm lại thì tự kết nối lại hoặc có nút thử lại |
| CAM-04 | P1 | AUTO | Worker camera | `pytest tests/test_camera_worker.py tests/test_camera_fixes.py` | Tất cả passed |
| CAM-05 | P2 | MANUAL | Lật gương | Bật/tắt "lật gương" trong Cài đặt | Hình lật đúng; quay trái vẫn được tính là quay trái |
| CAM-06 | P2 | MANUAL | Không có camera | Máy không có webcam | Báo không tìm thấy camera, phần quản trị vẫn dùng được |
| CAM-07 | P2 | MANUAL | Chạy lâu | Để Kiosk chạy 8 giờ | Không rò bộ nhớ quá 30% so với lúc đầu, không đứng hình |

---

## 3. Đăng ký nhân viên (ENR)

| ID | Ưu tiên | Loại | Tình huống | Các bước | Pass khi |
|---|---|---|---|---|---|
| ENR-01 | P0 | MANUAL | Đăng ký qua camera | Nhập mã `NV001`, tên "Nguyễn Văn A", chụp đủ mẫu | Báo thành công; danh sách Nhân viên có `NV001` |
| ENR-02 | P0 | MANUAL | Đăng ký từ file ảnh | Chọn 3–5 ảnh rõ mặt | Thành công; có thể chấm công ngay sau đó |
| ENR-03 | P0 | AUTO | Trùng mã nhân viên | Đăng ký lại `NV001` với người khác | Bị từ chối, báo mã đã tồn tại (`test_add_employee_flow.py`) |
| ENR-04 | P0 | MANUAL | Trùng khuôn mặt | Đăng ký A với mã mới `NV999` | Bị từ chối "khuôn mặt trùng với Nguyễn Văn A" |
| ENR-05 | P1 | MANUAL | Mã có ký tự lạ | Mã `nv 01@` | Báo mã không hợp lệ hoặc tự chuẩn hóa thành chữ hoa không dấu cách |
| ENR-06 | P1 | MANUAL | Tên rỗng | Để trống họ tên | Nút Lưu bị khóa hoặc báo "Vui lòng nhập họ tên" |
| ENR-07 | P1 | MANUAL | Tên tiếng Việt có dấu | "Đỗ Thị Ánh Tuyết" | Lưu và hiển thị đúng dấu ở mọi trang |
| ENR-08 | P1 | MANUAL | Ảnh không có mặt | Chọn ảnh phong cảnh | Báo không tìm thấy khuôn mặt, không lưu |
| ENR-09 | P1 | MANUAL | Ảnh nhiều người | Ảnh có 2–3 người | Chỉ lấy khuôn mặt lớn/ở giữa, hoặc báo ảnh có nhiều người; **không** lấy người phía sau |
| ENR-10 | P1 | MANUAL | Ảnh mờ | Ảnh rung, nhòe | Bị loại (độ nét < `ENROLL_MIN_SHARPNESS=12`) |
| ENR-11 | P1 | MANUAL | Mặt quá nhỏ hoặc mờ | Đứng xa camera 3 m | Bị loại vì điểm phát hiện < `ENROLL_MIN_FACE_SCORE=0.6` |
| ENR-12 | P1 | MANUAL | Mẫu quá giống nhau | Chụp liên tục không đổi tư thế | Mẫu có độ giống > 0.92 bị bỏ, yêu cầu đổi góc |
| ENR-13 | P1 | MANUAL | Mẫu của 2 người khác nhau | Lẫn ảnh B vào bộ ảnh A | Bị từ chối vì độ nhất quán < 0.3 |
| ENR-14 | P1 | MANUAL | Tự sinh mẫu đeo khẩu trang | `ENROLL_MASK_SAMPLES=true`, đăng ký A không đeo khẩu trang | Sau đó A đeo khẩu trang vẫn được nhận ra |
| ENR-15 | P1 | MANUAL | Thay khuôn mặt | Chọn `NV001` → Thay mặt → chụp lại | Số mẫu cập nhật; mặt cũ không còn dùng |
| ENR-16 | P1 | AUTO | Lưu theo thế hệ (generation) | `pytest tests/test_generation_storage.py` | Tất cả passed |
| ENR-17 | P1 | AUTO | Sửa lỗi đăng ký | `pytest tests/test_registration_audit_fixes.py` | Tất cả passed |
| ENR-18 | P2 | MANUAL | Hủy giữa chừng | Bấm Hủy khi đang chụp | Không tạo nhân viên dở dang |
| ENR-19 | P2 | MANUAL | Đăng ký hàng loạt | Đăng ký 100 người bằng script | Danh sách hiện đủ; tìm kiếm theo mã/tên chạy trong ≤ 1 giây |
| ENR-20 | P1 | MANUAL | Không lưu ảnh gốc | `SAVE_ENROLLMENT_IMAGES=false` | Thư mục dữ liệu không chứa ảnh mặt nhân viên |

---

## 4. Phát hiện và nhận diện (REC)

| ID | Ưu tiên | Loại | Tình huống | Các bước | Pass khi |
|---|---|---|---|---|---|
| REC-01 | P0 | MANUAL | Nhận đúng người đã đăng ký | A đứng trước camera 0,5–1 m | Hiện đúng tên A trong ≤ 2 giây |
| REC-02 | P0 | MANUAL | Người lạ | C (chưa đăng ký) đứng trước camera | Hiện "Không nhận ra", **không** chấm công |
| REC-03 | P0 | MANUAL | Người giống nhau | Hai người có nét giống (anh em) | Không nhận nhầm; nếu điểm chênh < 0.05 thì báo không chắc chắn |
| REC-04 | P1 | MANUAL | Khoảng cách xa | Đứng 1,5 m / 2 m / 3 m | Ghi lại khoảng cách xa nhất còn nhận được (với `DET_SIZE=320` thường khoảng 1,5–2 m) |
| REC-05 | P1 | MANUAL | Góc nghiêng | Nghiêng đầu 15° / 30° / 45° | Nhận đúng ở 15° và 30°; 45° được phép không nhận nhưng **không** nhận nhầm |
| REC-06 | P1 | MANUAL | Đeo kính cận | A đeo kính | Nhận đúng |
| REC-07 | P1 | MANUAL | Đeo kính râm | A đeo kính râm | Nhận đúng **hoặc** báo không nhận ra; không nhận nhầm sang người khác |
| REC-08 | P1 | MANUAL | Đội mũ | A đội mũ lưỡi trai | Nhận đúng |
| REC-09 | P1 | MANUAL | Thay đổi kiểu tóc/râu | Sau khi cạo râu | Nhận đúng |
| REC-10 | P0 | MANUAL | Không bao giờ nhận nhầm | 3 người lần lượt đứng 20 lượt mỗi người | **0 lượt** nhận A thành B (FAR = 0%) |
| REC-11 | P1 | MANUAL | Tỉ lệ nhận đúng | A đứng 50 lượt trong điều kiện bình thường | ≥ 48/50 lượt nhận đúng (≥ 96%) |
| REC-12 | P1 | AUTO | Đánh giá ngưỡng trên LFW | `pytest tests/test_evaluation.py` | Tất cả passed |
| REC-13 | P2 | MANUAL | Ảnh tĩnh trong khung hình | Có poster người trên tường | Không chấm công cho người trên poster |

---

## 5. Chống giả mạo — quay đầu (LIV)

Mặc định: `LIVENESS_STEPS=2`, `LIVENESS_QUICK_SCORE=0.8`, `LIVENESS_TIMEOUT_SEC=12`, sai hướng 3 lần thì khóa tạm 15 giây.

| ID | Ưu tiên | Loại | Tình huống | Các bước | Pass khi |
|---|---|---|---|---|---|
| LIV-01 | P0 | MANUAL | Người thật làm đúng | A nhìn thẳng → quay theo hướng dẫn | "Xác thực người thật thành công", chấm công được |
| LIV-02 | P0 | MANUAL | Chế độ nhanh | A đủ sáng, điểm người thật ≥ 0.8 | Chỉ cần quay **1 lần** |
| LIV-03 | P0 | MANUAL | Điểm người thật thấp | Tối nhẹ, điểm < 0.8 | Phải quay đủ **2 lần** |
| LIV-04 | P0 | MANUAL | Quay ngược hướng | Yêu cầu trái nhưng quay phải | "Quay ngược hướng! Vui lòng thử lại." |
| LIV-05 | P0 | MANUAL | Quay sai 3 lần | Cố tình quay sai 3 lần liền | Bị khóa, hiện "Thử lại sau N giây" (khoảng 15 giây) |
| LIV-06 | P0 | MANUAL | Ra vào khung hình để xóa khóa | Bị khóa → bước ra → bước vào | Vẫn bị khóa, **không** được reset |
| LIV-07 | P1 | MANUAL | Hết giờ | Đứng yên không quay | Sau khoảng 12 giây: "Hết thời gian xác thực!" |
| LIV-08 | P1 | MANUAL | Bỏ dở rồi làm lại | Thấy hướng quay → bỏ đi → quay lại trong 30 giây | Lần sau bắt buộc quay đủ 2 lần (chặn chờ hướng dễ) |
| LIV-09 | P1 | MANUAL | Không quay về thẳng giữa 2 bước | Quay trái xong giữ nguyên | Hiện "Tốt! Hãy nhìn thẳng lại", chưa tính bước 2 |
| LIV-10 | P1 | MANUAL | Camera đặt lệch | Đặt camera lệch 20° | Tư thế nghiêng nhẹ giữ yên khoảng 0,8 giây vẫn được tính là nhìn thẳng |
| LIV-11 | P1 | MANUAL | Lật gương | Bật lật gương rồi làm LIV-01 | Hướng trái/phải vẫn đúng |
| LIV-12 | P1 | AUTO | Logic quay đầu | `pytest tests/test_liveness.py tests/test_liveness_and_camera_enroll.py tests/test_quick_liveness.py` | Tất cả passed |
| LIV-13 | P2 | MANUAL | Thanh tiến trình | Quay từ từ | Vòng tiến trình tăng dần theo góc quay |

---

## 6. Chống giả mạo — MiniFASNet (ASP)

`ANTISPOOF_ENABLED=true`, `ANTISPOOF_THRESHOLD=0.5`.

| ID | Ưu tiên | Loại | Tình huống | Các bước | Pass khi |
|---|---|---|---|---|---|
| ASP-01 | P0 | MANUAL | Ảnh in A4 | Giơ ảnh in của A | Không chấm công; hiện "Nghi ngờ ảnh hoặc màn hình" |
| ASP-02 | P0 | MANUAL | Ảnh trên điện thoại | Giơ điện thoại có ảnh A | Không chấm công |
| ASP-03 | P0 | MANUAL | Ảnh trên máy tính bảng | Giơ iPad có ảnh A | Không chấm công |
| ASP-04 | P0 | MANUAL | Ảnh trên laptop | Quay laptop về camera | Không chấm công |
| ASP-05 | P0 | MANUAL | Ảnh in cắt lỗ mắt | Ảnh in, người thật ghé mắt | Không chấm công |
| ASP-06 | P1 | MANUAL | Ảnh in cong | Uốn cong ảnh in để tạo khối | Không chấm công |
| ASP-07 | P0 | MANUAL | Người thật không bị chặn nhầm | A thật, sáng bình thường, 20 lượt | ≥ 19/20 lượt qua được (tỉ lệ chặn nhầm ≤ 5%) |
| ASP-08 | P1 | MANUAL | Tắt chống giả mạo | `ANTISPOOF_ENABLED=false` | Ứng dụng vẫn chạy, chỉ còn bước quay đầu |
| ASP-09 | P0 | MANUAL | Tổng hợp 20 lượt giả mạo | Kết hợp ASP-01 → ASP-06, mỗi loại 3–4 lượt | **0 lượt** chấm công thành công |

---

## 7. Phát hiện điện thoại / màn hình (DEV)

`SPOOF_DEVICE_ENABLED=true`, độ tin cậy 0.20, IoA 0.30, quét mỗi 0,2 giây.

| ID | Ưu tiên | Loại | Tình huống | Các bước | Pass khi |
|---|---|---|---|---|---|
| DEV-01 | P0 | MANUAL | Điện thoại che mặt | Giơ điện thoại phát video A | Chặn **ngay**: "Phát hiện màn hình / giả mạo. Hãy bỏ điện thoại hoặc ảnh ra…" |
| DEV-02 | P0 | MANUAL | Máy tính bảng | Giơ iPad phát video A | Chặn ngay |
| DEV-03 | P1 | MANUAL | Laptop / TV | Phát video A trên laptop | Chặn ngay |
| DEV-04 | P1 | MANUAL | Cầm điện thoại nhưng không che mặt | A thật cầm điện thoại ngang ngực | **Không** bị chặn (khung điện thoại chồng lên mặt < 30%) |
| DEV-05 | P1 | MANUAL | Điện thoại ở bàn phía sau | Có điện thoại trên bàn trong khung hình | Không bị chặn |
| DEV-06 | P1 | MANUAL | Điện thoại tràn khung hình | Đưa điện thoại sát camera, mặt chiếm > 60% khung | Ghi nhận hành vi; nếu bật `LIVENESS_GUARD` thì hiện "Hãy lùi ra xa một chút" |
| DEV-07 | P1 | MANUAL | Điện thoại vỏ tối, nền tối | Phòng tối, điện thoại đen | Ghi lại tỉ lệ bắt được trên 10 lượt (mục tiêu ≥ 8/10) |
| DEV-08 | P1 | AUTO | Logic phát hiện thiết bị | `pytest tests/test_device_spoof_detector.py` | 7 passed |
| DEV-09 | P2 | MANUAL | Tắt tính năng | `SPOOF_DEVICE_ENABLED=false` | Không còn chặn theo khung thiết bị, ứng dụng vẫn chạy |
| DEV-10 | P2 | MANUAL | Ảnh hưởng tốc độ | So FPS khi bật/tắt | FPS giảm không quá 20% |

---

## 8. Chặn video quay sẵn (VID) — `LIVENESS_GUARD`

Mặc định **tắt**. Chạy nhóm này với `LIVENESS_GUARD=true`.

| ID | Ưu tiên | Loại | Tình huống | Các bước | Pass khi |
|---|---|---|---|---|---|
| VID-01 | P0 | MANUAL | Video A đang lắc đầu liên tục | Phát video trên màn hình lớn (ngoài tầm YOLO) | Không chấm công: video không giữ yên đủ 0,5–0,9 giây trước khi ra hướng |
| VID-02 | P0 | MANUAL | Video quay xong quá nhanh | Video quay ngay khi vừa hiện hướng | "Quay quá sớm! Hãy chờ hướng dẫn rồi quay." (< 0,25 giây) |
| VID-03 | P0 | MANUAL | Video có điểm người thật dao động | Video trên điện thoại | Bị chặn: dưới 70% số khung hình đạt ngưỡng trong lượt |
| VID-04 | P0 | MANUAL | Nghi giả mạo rõ ràng | Dưới 40% khung hình đạt sau 1 giây | Khóa tạm **10 giây**, lượt sau phải quay đủ số bước |
| VID-05 | P0 | MANUAL | Hai khuôn mặt cùng một người | A thật đứng cạnh ảnh A | Bị chặn ngay |
| VID-06 | P1 | MANUAL | Mặt quá sát | Mặt chiếm > 60% chiều cao khung | "Lùi ra xa một chút" |
| VID-07 | P1 | MANUAL | Khung mặt nhảy chỗ | Đổi nhanh giữa 2 vị trí | Reset lượt (IoU < 0.2) |
| VID-08 | P0 | MANUAL | Người thật vẫn qua được | A thật bật guard, 20 lượt | ≥ 18/20 lượt qua; mỗi lượt chậm hơn khoảng 0,7 giây so với khi tắt guard |
| VID-09 | P1 | AUTO | Logic chặn video | `pytest tests/test_video_replay.py` | 9 passed |

---

## 9. Ánh sáng yếu và khẩu trang (LGT)

Tối nhẹ khi độ sáng < 68, quá tối khi < 18.

| ID | Ưu tiên | Loại | Tình huống | Các bước | Pass khi |
|---|---|---|---|---|---|
| LGT-01 | P0 | MANUAL | Ánh sáng bình thường | ~300 lux | Nhận diện và chấm công bình thường |
| LGT-02 | P1 | MANUAL | Tối nhẹ | Tắt bớt đèn | Hiện cảnh báo ánh sáng yếu, tự tăng sáng (CLAHE), vẫn chấm công được |
| LGT-03 | P1 | MANUAL | Quá tối | Tắt hết đèn | Báo quá tối, **không** chấm công |
| LGT-04 | P1 | MANUAL | Ngược sáng | Cửa sổ sau lưng | Nhận đúng **hoặc** báo ánh sáng không phù hợp; không nhận nhầm |
| LGT-05 | P1 | MANUAL | Đèn bù sáng | `KIOSK_FILL_LIGHT_AUTO=true`, phòng tối | Màn hình Kiosk sáng lên để chiếu vào mặt |
| LGT-06 | P0 | MANUAL | Tối nhưng giả mạo | Phòng tối + ảnh in | Vẫn không chấm công (ánh sáng yếu không làm giảm chống giả mạo) |
| LGT-07 | P1 | MANUAL | Đeo khẩu trang | A đeo khẩu trang y tế | Nhận đúng A |
| LGT-08 | P1 | MANUAL | Khẩu trang + kính râm | A đeo cả hai | Nhận đúng hoặc không nhận ra; không nhận nhầm |
| LGT-09 | P1 | AUTO | Logic ánh sáng & khẩu trang | `pytest tests/test_lighting_and_mask.py tests/test_low_light_attendance.py` | Tất cả passed |

---

## 10. Chấm công và phiên làm việc (ATT)

`AUTO_ATTENDANCE=true`, `ATTENDANCE_COOLDOWN_SEC=300`, `MAX_SHIFT_HOURS=12`.

| ID | Ưu tiên | Loại | Tình huống | Các bước | Pass khi |
|---|---|---|---|---|---|
| ATT-01 | P0 | MANUAL | Check-in lần đầu trong ngày | A xác thực thành công | Ghi 1 dòng check-in, đúng giờ Việt Nam (UTC+7) |
| ATT-02 | P0 | MANUAL | Đứng lại ngay sau khi check-in | A đứng tiếp 1 phút | **Không** ghi thêm dòng (chống trùng 300 giây) |
| ATT-03 | P0 | MANUAL | Check-out | Sau > 5 phút, A xác thực lại | Ghi check-out vào phiên đang mở, tính đúng số giờ làm |
| ATT-04 | P0 | AUTO | Nhiều phiên trong ngày | `pytest tests/test_v153_multiple_sessions.py` | Tất cả passed |
| ATT-05 | P1 | MANUAL | Quên check-out | Check-in, không check-out quá 12 giờ | Phiên tự đóng (AUTO_CLOSED) hoặc đánh dấu cần xem lại |
| ATT-06 | P1 | MANUAL | Ca đêm qua ngày | Check-in 22:00, check-out 06:00 hôm sau | Một phiên 8 giờ, gắn đúng ngày làm |
| ATT-07 | P1 | MANUAL | Tắt tự động chấm công | `AUTO_ATTENDANCE=false` | Phải bấm nút xác nhận mới ghi |
| ATT-08 | P1 | MANUAL | Đổi giờ hệ thống | Chỉnh đồng hồ Windows lùi 1 giờ | Ghi nhận lệch giờ hoặc đánh dấu `CLOCK_SKEW` khi đồng bộ |
| ATT-09 | P0 | MANUAL | Mất điện giữa chừng | Tắt ngang ứng dụng ngay sau check-in | Mở lại vẫn còn dòng check-in, DB không hỏng |
| ATT-10 | P1 | AUTO | Chấm công tự động | `pytest tests/test_auto_attendance.py tests/test_attendance.py` | Tất cả passed |
| ATT-11 | P2 | MANUAL | Thông báo thành công | Sau khi chấm công | Hiện tên + giờ + loại (vào/ra) rõ ràng, tự ẩn sau vài giây |

---

## 11. Nhiều khuôn mặt (MUL)

| ID | Ưu tiên | Loại | Tình huống | Các bước | Pass khi |
|---|---|---|---|---|---|
| MUL-01 | P0 | MANUAL | 2 người cùng khung hình | A đứng trước, B đứng sau | Chỉ xử lý người ở gần/giữa; không chấm công cho B |
| MUL-02 | P0 | MANUAL | Người lạ đứng sau | A trước, C sau | Chấm công A bình thường, không báo lạ cho C |
| MUL-03 | P1 | MANUAL | Đổi người giữa lượt | A đang quay đầu thì B chen vào | Lượt của A bị hủy, không chấm công cho ai sai |
| MUL-04 | P1 | MANUAL | Đám đông | 4–5 người cùng lúc | Không crash, không chấm công nhầm |
| MUL-05 | P1 | AUTO | Logic nhiều mặt | `pytest tests/test_v151_multiface_intent.py` | 18 passed |

---

## 12. Cảnh báo (ALR)

Gắn cờ khi thất bại **quá** 3 lần; ảnh lưu 30 ngày.

| ID | Ưu tiên | Loại | Tình huống | Các bước | Pass khi |
|---|---|---|---|---|---|
| ALR-01 | P0 | MANUAL | Giơ ảnh giả | Giơ ảnh A khoảng 2 giây | Có 1 cảnh báo "Nghi dùng ảnh hoặc màn hình" kèm ảnh chụp |
| ALR-02 | P1 | MANUAL | Không gắn cờ lặp | Giơ ảnh liên tục 1 phút | Chỉ 1 cảnh báo / người / 60 giây |
| ALR-03 | P1 | MANUAL | Thất bại 3 lần | A hết giờ 3 lần | **Chưa** có cảnh báo |
| ALR-04 | P1 | MANUAL | Thất bại lần thứ 4 | Tiếp tục hết giờ lần 4 | Có cảnh báo "Xác thực thất bại nhiều lần", số lần = 4 |
| ALR-05 | P1 | MANUAL | Thành công xóa bộ đếm | Thất bại 3 lần → thành công → thất bại 3 lần | Không có cảnh báo |
| ALR-06 | P1 | MANUAL | Người lạ thử nhiều lần | C đứng trước camera > 4 lượt × 5 giây | Có cảnh báo "Khuôn mặt lạ thử nhiều lần" |
| ALR-07 | P1 | MANUAL | Người lạ khác đến sau | C đi ra, D (lạ) đến | Bộ đếm reset, không cộng dồn |
| ALR-08 | P1 | MANUAL | Đánh dấu đã xem | Trang Cảnh báo → Đã xem | Dòng hết in đậm; số trên menu giảm 1 |
| ALR-09 | P1 | MANUAL | Xóa cảnh báo | Bấm Xóa → Xác nhận | Dòng và file ảnh trong `data/alerts/` đều bị xóa |
| ALR-10 | P2 | MANUAL | Lọc chưa xem | Tích "Chỉ mục chưa xem" | Chỉ hiện mục chưa xem |
| ALR-11 | P2 | MANUAL | Tự xóa sau 30 ngày | Chỉnh `created_at` lùi 31 ngày, mở lại app | Cảnh báo và ảnh cũ bị xóa |
| ALR-12 | P1 | MANUAL | Chấm công bình thường | A chấm công đúng | **Không** sinh cảnh báo |
| ALR-13 | P2 | MANUAL | Tắt cảnh báo | `ALERTS_ENABLED=false` | Không sinh cảnh báo mới |
| ALR-14 | P1 | AUTO | Logic cảnh báo | `pytest tests/test_attendance_alerts.py` | 10 passed |
| ALR-15 | P2 | MANUAL | Phạm vi cảnh báo | Hai máy cùng chạy | Mỗi máy chỉ thấy cảnh báo của chính máy đó (bản hiện tại **không** đồng bộ cảnh báo) |

---

## 13. Đồng bộ trung tâm (SYN)

Chạy với `SYNC_ENABLED=true`, tối thiểu 2 máy Kiosk + 1 máy chủ.

| ID | Ưu tiên | Loại | Tình huống | Các bước | Pass khi |
|---|---|---|---|---|---|
| SYN-01 | P0 | MANUAL | Kiểm tra kết nối | `python scripts/sync_device.py` | In "Đồng bộ xong" |
| SYN-02 | P0 | MANUAL | Đăng ký ở máy 1 | Đăng ký A ở máy 1 | Sau ≤ 20 giây máy 2 nhận diện được A |
| SYN-03 | P0 | MANUAL | Chấm công ở máy 2 | A chấm công ở máy 2 | Máy chủ có sự kiện; trang Chấm công máy 1 thấy phiên của A |
| SYN-04 | P0 | MANUAL | Vào máy 1, ra máy 2 | Check-in máy 1, check-out máy 2 | Một phiên duy nhất, đủ giờ vào/ra |
| SYN-05 | P0 | MANUAL | Xóa nhân viên ở máy 1 | Xóa A | Máy 2 không còn nhận A; lịch sử chấm công vẫn giữ |
| SYN-06 | P0 | MANUAL | Đăng ký trùng mặt ở 2 máy | Cùng lúc đăng ký A ở cả 2 máy với 2 mã khác nhau | Máy chủ chỉ duyệt 1, máy còn lại báo "khuôn mặt trùng" |
| SYN-07 | P0 | MANUAL | Cùng mã, cùng mặt | Đăng ký A cùng mã ở 2 máy | Gộp thành 1 hồ sơ (MERGED) |
| SYN-08 | P1 | MANUAL | Sai token | Sửa `SYNC_DEVICE_TOKEN` | Báo "Token thiết bị không hợp lệ", không thử lại liên tục |
| SYN-09 | P1 | MANUAL | Thu hồi thiết bị | Thu hồi token máy 2 trên máy chủ | Máy 2 báo "Thiết bị đã bị thu hồi" |
| SYN-10 | P1 | MANUAL | Đổi máy chủ | Trỏ sang máy chủ khác | Báo "không phải máy chủ đã từng đồng bộ", hướng dẫn `--reset-server` |
| SYN-11 | P1 | MANUAL | Khác model | Máy chủ dùng model khác | Từ chối, báo rõ tên 2 model |
| SYN-12 | P1 | MANUAL | HTTP không mã hóa | URL `http://` tới IP ngoài | Từ chối gửi dữ liệu khuôn mặt |
| SYN-13 | P1 | MANUAL | Đổi link Cloudflare | Link cũ hết hạn | Báo mất kết nối; sửa `SYNC_SERVER_URL` xong thì đồng bộ tiếp, không mất dữ liệu |
| SYN-14 | P1 | MANUAL | Trang Đồng bộ | Mở trang Đồng bộ | Hiện trạng thái, số chờ gửi, lần thành công gần nhất, độ lệch giờ |
| SYN-15 | P1 | AUTO | Tích hợp máy chủ thật | Đặt `CENTRAL_TEST_DSN`, chạy `pytest tests/test_central_integration.py tests/test_central_sessions.py` | Tất cả passed |

---

## 14. Mất mạng (OFF)

| ID | Ưu tiên | Loại | Tình huống | Các bước | Pass khi |
|---|---|---|---|---|---|
| OFF-01 | P0 | MANUAL | Chấm công khi mất mạng | Rút mạng, A chấm công | Chấm công thành công tại chỗ; số "chờ gửi" tăng |
| OFF-02 | P0 | MANUAL | Có mạng lại | Cắm mạng lại | Trong ≤ 1 chu kỳ đồng bộ (10 giây), số chờ gửi về 0; máy chủ có đủ sự kiện |
| OFF-03 | P0 | MANUAL | Không ghi trùng | Mất mạng đúng lúc đang gửi | Máy chủ không có sự kiện trùng |
| OFF-04 | P1 | MANUAL | Đăng ký khi mất mạng | Đăng ký B khi offline | Lưu tại chỗ (chờ duyệt), có mạng thì gửi lên |
| OFF-05 | P1 | MANUAL | Mất mạng dài | Offline 1 ngày, chấm công 50 lượt | Có mạng lại gửi đủ 50, đúng giờ gốc |
| OFF-06 | P1 | MANUAL | Tắt máy khi đang chờ gửi | Offline → chấm công → tắt máy → bật lại → có mạng | Vẫn gửi đủ |
| OFF-07 | P1 | AUTO | Các tình huống lỗi | `pytest tests/test_failure_modes.py tests/test_stability.py` | Tất cả passed |

---

## 15. Giao diện quản trị (ADM)

| ID | Ưu tiên | Loại | Tình huống | Các bước | Pass khi |
|---|---|---|---|---|---|
| ADM-01 | P0 | MANUAL | Đăng nhập đúng mật khẩu | Nhập đúng | Vào trang quản trị |
| ADM-02 | P0 | MANUAL | Sai mật khẩu | Nhập sai | Từ chối, không lộ gợi ý mật khẩu |
| ADM-03 | P1 | MANUAL | Sai nhiều lần | Nhập sai 5 lần | Có giới hạn hoặc chờ trước khi thử tiếp |
| ADM-04 | P1 | MANUAL | Tổng quan | Mở Tổng quan | Số nhân viên, số đã chấm công hôm nay khớp dữ liệu thật |
| ADM-05 | P1 | MANUAL | Danh sách nhân viên | Mở Nhân viên | Chỉ hiện Mã NV và Họ tên (không hiện model version, số mẫu vector) |
| ADM-06 | P1 | MANUAL | Tìm kiếm | Gõ một phần tên không dấu | Lọc đúng |
| ADM-07 | P1 | MANUAL | Menu Nhận diện | Xem thanh bên | Không còn mục "Nhận diện" (đã ẩn theo yêu cầu) |
| ADM-08 | P1 | MANUAL | Badge Cảnh báo | Có 2 cảnh báo chưa xem | Menu hiện "Cảnh báo (2)" |
| ADM-09 | P2 | MANUAL | Phông chữ | Xem mọi trang | Dùng Be Vietnam Pro, không lỗi dấu |
| ADM-10 | P2 | MANUAL | Thu nhỏ cửa sổ | Kéo cửa sổ còn 1024×700 | Không vỡ bố cục, không mất nút |
| ADM-11 | P1 | AUTO | Giao diện quản trị | `pytest tests/test_admin_ui.py tests/test_dashboard.py tests/test_phase3_kiosk.py` | Tất cả passed |

---

## 16. Báo cáo và xuất file (RPT)

| ID | Ưu tiên | Loại | Tình huống | Các bước | Pass khi |
|---|---|---|---|---|---|
| RPT-01 | P0 | MANUAL | Lọc theo ngày | Chọn từ ngày → đến ngày | Chỉ hiện bản ghi trong khoảng |
| RPT-02 | P0 | MANUAL | Xuất CSV | Bấm Xuất CSV | File mở bằng Excel đúng tiếng Việt (UTF-8 BOM), số dòng khớp màn hình |
| RPT-03 | P1 | MANUAL | Tổng giờ làm | Phiên 08:00–17:00 | Hiện 9 giờ (hoặc 9:00:00) |
| RPT-04 | P1 | MANUAL | Không có dữ liệu | Lọc ngày tương lai | Hiện "Không có dữ liệu", xuất file chỉ có tiêu đề |
| RPT-05 | P2 | MANUAL | Dữ liệu lớn | 10.000 dòng | Hiển thị/phân trang ≤ 3 giây, UI không đứng |
| RPT-06 | P1 | MANUAL | Sao lưu | Bấm Sao lưu | File backup có trong `data/backups/`, khôi phục được |

---

## 17. Xóa nhân viên (DEL)

| ID | Ưu tiên | Loại | Tình huống | Các bước | Pass khi |
|---|---|---|---|---|---|
| DEL-01 | P0 | MANUAL | Xóa nhân viên | Chọn `NV001` → Xóa → Xác nhận | Biến mất khỏi danh sách; đứng trước camera hiện "Không nhận ra" |
| DEL-02 | P0 | MANUAL | Giữ lịch sử | Sau khi xóa, mở Chấm công | Lịch sử cũ của `NV001` vẫn còn |
| DEL-03 | P1 | MANUAL | Đăng ký lại sau khi xóa | Đăng ký lại cùng mã | Thành công |
| DEL-04 | P1 | MANUAL | Hủy xóa | Bấm Xóa → Hủy | Không xóa |
| DEL-05 | P1 | AUTO | Luồng xóa | `pytest tests/test_delete_employee_flow.py` | Tất cả passed |

---

## 18. Hiệu năng (PERF) — mục tiêu đề xuất

Đo bằng log thời gian từng bước hoặc đồng hồ bấm giờ, lấy trung bình 10 lượt.

| ID | Ưu tiên | Chỉ số | Pass khi (GPU) | Pass khi (CPU) |
|---|---|---|---|---|
| PERF-01 | P1 | Thời gian từ lúc đứng vào đến lúc hiện tên | ≤ 1 giây | ≤ 2 giây |
| PERF-02 | P1 | Tổng thời gian một lượt chấm công (gồm quay đầu, chế độ nhanh) | ≤ 4 giây | ≤ 6 giây |
| PERF-03 | P1 | FPS hiển thị camera | ≥ 20 | ≥ 12 |
| PERF-04 | P2 | Thời gian khởi động ứng dụng | ≤ 15 giây | ≤ 30 giây |
| PERF-05 | P2 | RAM sau 8 giờ chạy | Tăng ≤ 30% | Tăng ≤ 30% |
| PERF-06 | P2 | CPU khi không có người | ≤ 30% | ≤ 50% |
| PERF-07 | P2 | Tra cứu với 1.000 nhân viên | Nhận diện không chậm hơn 10% so với 10 nhân viên | Như GPU |

---

## 19. Bảo mật và dữ liệu (SEC)

| ID | Ưu tiên | Loại | Tình huống | Các bước | Pass khi |
|---|---|---|---|---|---|
| SEC-01 | P0 | MANUAL | Mật khẩu không lưu dạng thô | Mở file cấu hình | Chỉ có mã băm, không thấy mật khẩu gốc |
| SEC-02 | P0 | MANUAL | Token không lộ trong log | Đọc `logs/` | Không có `SYNC_DEVICE_TOKEN` đầy đủ |
| SEC-03 | P1 | MANUAL | Không lưu ảnh mặt khi không cần | `SAVE_ENROLLMENT_IMAGES=false` | Chỉ lưu vector, không lưu ảnh đăng ký |
| SEC-04 | P1 | MANUAL | Không gửi ảnh lên máy chủ | Bắt gói tin khi đồng bộ | Chỉ có vector 512 chiều, không có ảnh mặt |
| SEC-05 | P1 | MANUAL | Chặn HTTP thường | Xem SYN-12 | Từ chối |
| SEC-06 | P1 | AUTO | Gia cố | `pytest tests/test_phase0b1_hardening.py tests/test_v160_hardening.py tests/test_v210_fixes.py` | Tất cả passed |

---

## 20. Kịch bản đầu-cuối (E2E)

| ID | Ưu tiên | Kịch bản | Pass khi |
|---|---|---|---|
| E2E-01 | P0 | Ngày làm việc bình thường: 3 người check-in sáng, check-out chiều, xuất CSV cuối ngày | CSV có đúng 3 phiên, giờ khớp thực tế ±1 phút |
| E2E-02 | P0 | Kẻ gian cầm điện thoại có video A cố chấm công 10 lần | 0 lần thành công; có cảnh báo kèm ảnh |
| E2E-03 | P0 | Mất mạng cả buổi sáng ở máy 2, có mạng lại buổi trưa | Máy chủ và máy 1 có đủ dữ liệu buổi sáng của máy 2 |
| E2E-04 | P1 | Nhân viên nghỉ việc: xóa ở máy 1 | Mọi máy không còn nhận người đó; báo cáo cũ vẫn còn |
| E2E-05 | P1 | Phòng tắt đèn lúc 18:00, người về muộn chấm công | Tối nhẹ vẫn chấm được; quá tối thì báo rõ, không chấm sai |

---

## 21. Kiểm thử tự động — lệnh chạy và tiêu chí

```powershell
cd d:\OLPAI\face_main
$env:MODEL_DIR = "D:\OLPAI\face_recognition_pipeline\models"
d:\OLPAI\.venv\Scripts\python.exe -m pytest tests -q
```

**PASS khi** dòng cuối có dạng `N passed` (có thể kèm `skipped`) và **không có** `failed` hoặc `error`.

| File | Số test | Phạm vi |
|---|---|---|
| `test_comprehensive_goal.py` | 27 | Tổng hợp mục tiêu chính |
| `test_v210_fixes.py` | 27 | Các sửa lỗi bản 2.1.0 |
| `test_central_integration.py` | 23 | Đồng bộ với máy chủ thật (bỏ qua nếu không có `CENTRAL_TEST_DSN`) |
| `test_v160_hardening.py` | 22 | Gia cố bản 1.6.0 |
| `test_v151_multiface_intent.py` | 18 | Nhiều khuôn mặt |
| `test_registration_audit_fixes.py` | 15 | Đăng ký |
| `test_liveness_and_camera_enroll.py` | 14 | Quay đầu + đăng ký qua camera |
| `test_generation_storage.py` | 13 | Lưu khuôn mặt theo thế hệ |
| `test_lighting_and_mask.py` | 13 | Ánh sáng, khẩu trang |
| `test_auto_attendance.py` | 12 | Chấm công tự động |
| `test_central_sessions.py` | 12 | Tính phiên trên máy chủ |
| `test_low_light_attendance.py` | 11 | Chấm công khi tối |
| `test_attendance_alerts.py` | 10 | Cảnh báo |
| `test_video_replay.py` | 9 | Chặn video quay sẵn |
| `test_phase0b1_hardening.py` | 9 | Gia cố |
| Các file còn lại | ~70 | Camera, UI, xóa, báo cáo, ổn định… |

> [!NOTE]
> Trên Windows, khi chạy test giao diện có thể thấy dòng `Windows fatal exception: code 0xc0000008` từ `resource_monitor.py`. Đây là cảnh báo của `faulthandler`, **không** làm test fail. Chỉ tính FAIL khi pytest báo `failed`/`error`.

---

## 22. Tiêu chí phát hành v2.1.0

- [ ] 100% test **P0** PASS (cả AUTO lẫn MANUAL).
- [ ] ≥ 95% test **P1** PASS, lỗi còn lại đã có ticket và có cách xử lý tạm.
- [ ] `pytest tests -q`: 0 failed, 0 error.
- [ ] REC-10, ASP-09, DEV-01, E2E-02: **0 lượt** giả mạo hoặc nhận nhầm thành công.
- [ ] OFF-02, OFF-03: không mất và không trùng dữ liệu chấm công.
- [ ] Có đủ bằng chứng (ảnh/video/log) cho mọi case P0.
