# OLPAI – Face Recognition & Automated Attendance System

<p align="center">
  <strong>AI-Powered Face Recognition Attendance System</strong>
  <br>
  Real-time face detection, face recognition and automated attendance management.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-1.5.3-blue.svg" alt="Version">
  <img src="https://img.shields.io/badge/Python-3.12-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/ONNX_Runtime-DirectML-green.svg" alt="ONNX Runtime">
  <img src="https://img.shields.io/badge/Platform-Windows-lightgrey.svg" alt="Platform">
  <img src="https://img.shields.io/badge/Status-Stable-brightgreen.svg" alt="Status">
</p>

---

## 1. Introduction

**OLPAI** is an AI-powered face recognition and automated attendance management system designed to identify registered employees in real time and record their attendance automatically.

The system integrates face detection, facial feature extraction, vector similarity search and attendance management into a unified computer vision pipeline.

OLPAI uses **SCRFD** for face detection, **ArcFace** for face embedding extraction, **Qdrant** for facial vector storage and similarity search, and **SQLite** for attendance records.

The application is designed to run on Windows with GPU acceleration through ONNX Runtime DirectML.

### Key objectives

- Automate employee attendance using facial recognition.
- Reduce manual attendance operations.
- Provide real-time face identification.
- Store and retrieve facial embeddings efficiently.
- Maintain structured attendance records.
- Provide a modular architecture for future development.

---

## 2. Key Features

### Face Detection
- Real-time face detection using SCRFD-10GF.
- Five facial landmarks detection.
- Face localization from webcam frames.
- Support for facial alignment before recognition.

### Face Recognition
- ArcFace-based facial feature extraction.
- 512-dimensional facial embeddings.
- Cosine similarity-based identity matching.
- Employee identification using registered face data.

### Employee Management
- Register new employees.
- Capture employee images using a webcam.
- Register employees from image folders.
- Batch employee registration.
- List registered employees.
- Delete employee records and associated face vectors.
- Check duplicate employee IDs.

### Automated Attendance
- Automatic employee identification.
- CHECK_IN and CHECK_OUT operations.
- Attendance countdown: 3–2–1.
- Automatic attendance window closing.
- Attendance data stored in SQLite.
- Working duration calculation.

### Performance and Visualization
- Separate UI and Worker threads.
- GPU inference through ONNX Runtime DirectML.
- Qdrant vector similarity search.
- Real-time webcam processing.
- Face and vector visualization utilities.

---

## 3. System Architecture

OLPAI follows a modular computer vision architecture.

```text
                 WEBCAM INPUT
                      |
                      v
              VIDEO FRAME CAPTURE
                      |
                      v
             SCRFD-10GF DETECTION
              Face + 5 Landmarks
                      |
                      v
               FACE ALIGNMENT
                  112 x 112
                      |
                      v
             ARCFACE EMBEDDING
                512-D VECTOR
                      |
                      v
              QDRANT VECTOR DB
              COSINE SIMILARITY
                      |
                      v
              IDENTITY MATCHING
                      |
                      v
             ATTENDANCE PROCESSING
                CHECK_IN / OUT
                      |
                      v
                SQLITE DATABASE
                      |
                      v
                 USER INTERFACE
```

### Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.12 |
| Face Detection | SCRFD-10GF |
| Face Recognition | ArcFace |
| Model Format | ONNX |
| Inference Runtime | ONNX Runtime DirectML |
| Vector Database | Qdrant Local |
| Relational Database | SQLite |
| Image Processing | OpenCV |
| Numerical Processing | NumPy |
| UI Processing | Main Thread + Worker Thread |

---

## 4. AI Models

OLPAI uses the InsightFace `buffalo_l` pretrained model package.

| Model | Purpose |
|---|---|
| `det_10g.onnx` | SCRFD face detection and five landmarks |
| `w600k_r50.onnx` | ArcFace face embedding extraction |
| `1k3d68.onnx` | 3D facial landmark model |
| `2d106det.onnx` | 2D facial landmark model |
| `genderage.onnx` | Age and gender estimation |

### Recognition Pipeline

**Step 1 – Face Detection**

SCRFD detects faces and estimates five facial landmarks.

**Step 2 – Face Alignment**

Detected faces are aligned using facial landmarks and normalized to the ArcFace input size of 112 × 112 pixels.

**Step 3 – Feature Extraction**

ArcFace converts each aligned face into a 512-dimensional embedding vector.

**Step 4 – Similarity Search**

Qdrant retrieves the closest registered facial vectors using cosine similarity.

**Step 5 – Identity Verification**

The similarity score is compared against the configured recognition threshold.

**Step 6 – Attendance Recording**

When an employee is recognized, the attendance module processes the appropriate CHECK_IN or CHECK_OUT operation.

---

## 5. Project Structure

```text
face_recognition_pipeline/
│
├── core/
│   ├── __init__.py
│   ├── attendance_db.py
│   ├── config.py
│   ├── face_detector.py
│   ├── face_recognizer.py
│   ├── font_utils.py
│   ├── pipeline.py
│   ├── vector_store.py
│   └── vector_visualizer.py
│
├── scripts/
│   ├── register_employee.py
│   ├── test_camera.py
│   └── visualize_pipeline.py
│
├── models/
│   └── models/
│       └── buffalo_l/
│           ├── det_10g.onnx
│           ├── w600k_r50.onnx
│           ├── 1k3d68.onnx
│           ├── 2d106det.onnx
│           └── genderage.onnx
│
├── data/
│   └── attendance.db
│
├── qdrant_storage/
│
├── .gitignore
├── requirements.txt
├── README.md
└── start.py
```

**Note:** Model files, employee face data, databases and runtime storage are local runtime assets. They are intentionally excluded from the Git repository.

---

## 6. Requirements

### Hardware

- Windows computer.
- Webcam.
- CPU compatible with the installed Python and ONNX Runtime packages.
- Compatible GPU and DirectML support for GPU acceleration.

### Software

- Windows 10/11.
- Python 3.12.
- Git.
- Required Python dependencies listed in `requirements.txt`.

GPU acceleration depends on the installed GPU driver, hardware compatibility and ONNX Runtime DirectML support.

---

## 7. Installation

### Step 1 – Clone the repository

```bash
git clone https://github.com/DucTrong104/FACE-detection.git
```

```bash
cd FACE-detection
```

### Step 2 – Create a virtual environment

```bash
python -m venv .venv
```

Activate it in PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3 – Install dependencies

```bash
python -m pip install --upgrade pip
```

```bash
pip install -r requirements.txt
```

### Step 4 – Prepare InsightFace models

Download and install the InsightFace `buffalo_l` model package according to the project's model configuration.

Ensure that the required ONNX model files are available in the directory expected by the application:

```text
models/models/buffalo_l/
```

Required model files include:

- `det_10g.onnx`
- `w600k_r50.onnx`

The additional model files should also be supplied if required by the configured InsightFace model package.

**Important:** The pretrained model weights are not included in this Git repository. Check the applicable model licensing terms before commercial deployment.

### Step 5 – Configure the environment

Prepare the environment variables required by the application.

Use `.env.example` as a configuration template if provided. Never commit actual credentials or secrets.

---

## 8. Running the Application

Run the main application:

```powershell
python start.py
```

Alternatively, using the project's virtual environment:

```powershell
.\.venv\Scripts\python.exe start.py
```

### Available commands

List registered employees:

```powershell
python start.py --list
```

Register an employee:

```powershell
python start.py --register
```

Visualize the recognition pipeline:

```powershell
python start.py --visualize
```

---

## 9. Employee Registration

OLPAI provides an employee registration utility.

Run:

```powershell
python scripts/register_employee.py
```

The registration utility supports:

- Webcam-based registration.
- Image-folder registration.
- Batch registration.
- Employee listing.
- Employee deletion.
- Duplicate employee ID validation.

Employee registration creates facial embeddings that are stored in Qdrant.

Adding a new employee does not require retraining the pretrained ArcFace model.

---

## 10. Database Design

OLPAI uses two separate data storage systems.

### Qdrant – Facial Vector Database

Qdrant Local stores employee-related facial embeddings and supports vector similarity search.

Main responsibilities:

- Store facial embeddings.
- Retrieve similar face vectors.
- Associate vectors with employee identifiers.
- Support employee vector management.

### SQLite – Attendance Database

SQLite stores attendance records and employee attendance information.

The attendance database includes fields such as:

| Field | Description |
|---|---|
| employee_id | Employee identifier |
| full_name | Employee full name |
| check_in | Check-in time |
| check_out | Check-out time |
| work_seconds | Total working duration |
| date | Attendance date |

Timestamps are recorded using the GMT+7 time zone.

---

## 11. Recognition Configuration

The face recognition threshold is configured through the application settings.

Current initial threshold:

```python
SIMILARITY_THRESHOLD = 0.5
```

This is a configurable starting value, not a universally validated recognition threshold.

The threshold should be calibrated using representative validation data and evaluated on an independent test dataset.

Recommended evaluation metrics:

- False Acceptance Rate (FAR).
- False Rejection Rate (FRR).
- True Acceptance Rate (TAR).
- Equal Error Rate (EER).
- Recognition latency.
- Processing throughput (FPS).

Recognition performance depends on camera quality, lighting, face pose, enrollment quality and deployment conditions.

---

## 12. Performance Architecture

OLPAI separates user interface processing from computationally intensive recognition tasks.

### Main Thread

Responsible for:

- User interface operations.
- Webcam display.
- User interaction.
- Attendance feedback.

### Worker Thread

Responsible for:

- Face detection.
- Face alignment.
- Embedding extraction.
- Vector similarity search.
- Recognition processing.

### GPU Acceleration

ONNX Runtime DirectML is used for GPU inference on compatible Windows hardware.

Qdrant and SQLite handle vector retrieval and attendance data operations separately from neural network inference.

---

## 13. Security and Privacy

Facial embeddings are biometric data and must be handled with appropriate security controls.

Recommended deployment practices:

- Protect employee biometric data.
- Restrict access to employee registration and deletion.
- Protect database files and local storage.
- Do not upload employee images or embeddings to public repositories.
- Secure backups and recovery procedures.
- Protect environment variables and credentials.
- Obtain appropriate authorization and consent before biometric data collection.
- Define data retention and deletion policies.

OLPAI v1.0.0 should not be considered a complete biometric security or anti-spoofing solution without additional security testing.

---

## 14. Current Limitations

The following areas require further validation or development:

- Recognition threshold calibration.
- Independent recognition accuracy evaluation.
- Presentation attack detection and anti-spoofing.
- Multi-camera concurrency testing.
- Backup and recovery procedures.
- Administrative dashboard and reporting.
- Production deployment hardening.

The system should be tested under real operating conditions before production deployment.

---

## 15. Roadmap

### Version 1.0.0 – Initial Release

- [x] Real-time face detection with SCRFD.
- [x] Face recognition with ArcFace.
- [x] 512-dimensional facial embeddings.
- [x] Qdrant Local vector storage.
- [x] SQLite attendance database.
- [x] Employee registration utility.
- [x] Automated CHECK_IN / CHECK_OUT.
- [x] GPU inference using DirectML.
- [x] Worker-thread processing architecture.

### Future Development

- [ ] Recognition benchmark and threshold calibration.
- [ ] Anti-spoofing and liveness detection.
- [ ] Attendance dashboard.
- [ ] Excel attendance export.
- [ ] Role-based access control.
- [ ] Multi-camera support.
- [ ] Automated database backup.
- [ ] Production deployment and monitoring.

---

## 16. Version

**Current Version:** v1.0.0  
**Release:** Initial OLPAI release  
**Repository:** https://github.com/DucTrong104/FACE-detection

---

## 17. License

The license for this repository and the licensing terms of third-party dependencies and pretrained model weights should be reviewed before redistribution or commercial deployment.

Do not assume that the project's source code license automatically grants redistribution rights for pretrained InsightFace model weights.

---

## 18. Author

**OLPAI – Face Recognition & Automated Attendance System**

GitHub: https://github.com/DucTrong104

---

<p align="center">
  <strong>OLPAI v1.0.0</strong>
  <br>
  AI-powered attendance automation.
</p>


---

## Đánh giá hiệu năng (v1.1.0)

Module `evaluation/` hỗ trợ đánh giá độ chính xác nhận diện (FAR, FRR, TAR, EER, biểu đồ phân phối & ROC) độc lập với hệ thống chấm công. Xem hướng dẫn chi tiết tại [evaluation/README.md](evaluation/README.md).

---

## Chống giả mạo cơ bản — Liveness (v1.2.0 Experimental)

Hệ thống bổ sung cơ chế **Challenge-Response** thử nghiệm trong `core/liveness.py` trước khi cho phép chấm công `CHECK_IN` / `CHECK_OUT`:
- Yêu cầu người dùng thực hiện ngẫu nhiên một thử thách (`Quay đầu sang TRÁI`, `Quay đầu sang PHẢI`, hoặc `Tiến SÁT camera hơn`) trong thời gian giới hạn (`8s`).
- Kiểm tra dựa trên 5-point landmarks của SCRFD và kích thước bounding box (không dùng nháy mắt do 5 điểm landmarks chưa đủ tin cậy).
- **Giới hạn:** Đây là cơ chế thử nghiệm mức cơ bản cho đồ án, chưa thay thế các hệ thống anti-spoofing chuyên sâu (3D/IR/passive liveness) và cần kiểm thử thực tế trước khi đánh giá độ tin cậy.

**Chạy unit test liveness:**
```powershell
d:\OLPAI\.venv\Scripts\python.exe -m unittest core/test_liveness.py -v
```
