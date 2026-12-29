# Face Recognition & Automated Attendance System

<p align="center">
  <strong>AI-Powered Face Recognition Attendance System</strong>
  <br>
  Real-time multi-face detection, face recognition and intent-based attendance management.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-2.0.0-blue.svg" alt="Version">
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/UI-PySide6-41CD52.svg" alt="PySide6">
  <img src="https://img.shields.io/badge/ONNX_Runtime-CPU_%7C_DirectML-green.svg" alt="ONNX Runtime">
  <img src="https://img.shields.io/badge/Platform-Windows-lightgrey.svg" alt="Platform">
  <img src="https://img.shields.io/badge/Tests-217%20%2B%20CI-brightgreen.svg" alt="Tests">
</p>

---

## 1. Introduction

This system is an AI-powered face recognition and attendance management application designed to identify registered employees in real time and manage attendance through explicit user confirmation.

The system integrates multi-face detection, facial feature extraction, vector similarity search, liveness challenge-response and attendance management into a unified computer vision pipeline.

It uses **SCRFD** for face detection, **ArcFace** for face embedding extraction, **Qdrant** for facial vector storage and similarity search, and **SQLite** for attendance records.

The application is designed to run locally on Windows on CPU by default. GPU acceleration through ONNX Runtime DirectML is optional (see [requirements-directml.txt](requirements-directml.txt)).

### Key objectives

- Automate employee identification using facial recognition.
- Support multiple faces within a camera frame.
- Reduce attendance errors caused by ambiguous face selection.
- Require explicit CHECK_IN / CHECK_OUT intent and confirmation.
- Improve attendance data integrity.
- Provide real-time face identification and liveness challenge-response.
- Maintain a modular architecture for future development.

---

## 2. Key Features

### Face Detection

- Real-time face detection using SCRFD-10GF.
- Five facial landmarks detection.
- Multiple face detection within a single webcam frame.
- Face localization and alignment.
- Per-face error isolation to prevent one failed face from interrupting the processing of other faces.

### Face Recognition

- ArcFace-based facial feature extraction.
- 512-dimensional facial embeddings.
- Cosine similarity-based identity matching.
- Employee identification using registered face data.
- Qdrant vector similarity search.

### Multi-Face Recognition

- Process multiple detected faces in a single frame.
- Display detected faces independently.
- Isolate recognition errors for individual faces.
- Select one attendance candidate using a centered Priority Zone.
- Prioritize the largest eligible face by bounding-box area.
- Apply selection hysteresis and grace frames to reduce rapid switching.

### Employee Management

- Register new employees.
- Capture employee images using a webcam.
- Register employees from image folders.
- Batch employee registration.
- List registered employees.
- Delete employee records and associated face vectors.
- Check duplicate employee IDs.

### Intent-Based Attendance

- Explicit CHECK_IN and CHECK_OUT selection.
- Require the selected employee to remain continuously identified.
- Require liveness validation before attendance intent is accepted.
- Display a final confirmation containing employee information and attendance action.
- Record attendance only after explicit confirmation.
- Cancel pending confirmation when face continuity is lost or identity changes.
- Reject stale recognition results.
- Prevent duplicate and invalid attendance transitions.

### Liveness Challenge-Response

- Randomized challenge-response mechanism.
- Two random head turns in a row, returning to center in between; turning the wrong way fails the attempt.
- Temporary lock after repeated wrong turns.
- Passive anti-spoofing (MiniFASNet) that scores whether the face is a real person or a photo/screen.
- Challenge timeout.
- Liveness validation bound to the selected employee and face tracking continuity.

**Note:** The current liveness mechanism is experimental and is not a production-grade presentation attack detection system.

### Admin Dashboard and Reports

- Password-protected PySide6 administration area (scrypt hash, temporary lock after repeated failures).
- Duplicate-face scan across employee IDs.
- Legacy standalone Tkinter dashboard (no password).
- Attendance record search and filtering.
- Date-range filtering.
- Dashboard attendance statistics.
- Paginated attendance records.
- CSV export using UTF-8 BOM encoding.
- Export all records matching the current filters.

### Performance, Logging and Stability

- Separate UI and Worker threads.
- CPU inference by default, optional GPU inference through DirectML or CUDA.
- Recognition metadata snapshot cache.
- Rotating application logs.
- Resource monitoring for RAM and CPU.
- SQLite database backup and restore validation.
- Graceful handling of worker errors.
- Safe camera worker shutdown.

---

## 3. System Architecture

The system follows a modular computer vision architecture.

```text
                    WEBCAM INPUT
                         |
                         v
                 VIDEO FRAME CAPTURE
                         |
                         v
                 SCRFD-10GF DETECTION
                  Multiple Faces
                   + 5 Landmarks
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
                 PRIORITY ZONE SELECTOR
                  Centered Fixed Zone
                         |
                         v
                  SELECTED EMPLOYEE
                         |
                         v
                 LIVENESS CHALLENGE
                         |
                         v
                 ATTENDANCE INTENT
                   CHECK_IN / OUT
                         |
                         v
                 FINAL CONFIRMATION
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
| Inference Runtime | ONNX Runtime (CPU, optional DirectML / CUDA) |
| Anti-Spoofing | MiniFASNet V2 + V1SE (ONNX) |
| Vector Database | Qdrant Local or Qdrant Server |
| Relational Database | SQLite |
| Image Processing | OpenCV |
| Numerical Processing | NumPy |
| Administration & Kiosk UI | PySide6 |
| Legacy UI | Tkinter, OpenCV |
| UI Processing | Main Thread + Worker Thread |

---

## 4. AI Models

The system uses the InsightFace `buffalo_l` pretrained model package.

| Model | Purpose |
|---|---|
| `det_10g.onnx` | SCRFD face detection and five landmarks |
| `w600k_r50.onnx` | ArcFace face embedding extraction |
| `1k3d68.onnx` | 3D facial landmark model |
| `2d106det.onnx` | 2D facial landmark model |
| `genderage.onnx` | Age and gender estimation |

### Recognition Pipeline

**Step 1 – Face Detection**

SCRFD detects multiple faces and estimates five facial landmarks in each frame.

**Step 2 – Face Alignment**

Detected faces are aligned using facial landmarks and normalized to the ArcFace input size of 112 × 112 pixels.

**Step 3 – Feature Extraction**

ArcFace converts each aligned face into a 512-dimensional embedding vector.

**Step 4 – Similarity Search**

Qdrant retrieves the closest registered facial vectors using cosine similarity.

**Step 5 – Identity Verification**

The similarity score is compared against the configured recognition threshold.

**Step 6 – Priority Selection**

The Priority Zone Selector determines which recognized employee is eligible for attendance interaction.

Only faces whose bounding-box center falls inside the centered Priority Zone are eligible. When multiple eligible faces are present, the selector prioritizes the largest bounding-box area.

**Step 7 – Liveness Validation**

The selected employee must pass the configured liveness challenge before requesting attendance.

**Step 8 – Attendance Intent and Confirmation**

The employee selects CHECK_IN or CHECK_OUT. The system revalidates identity continuity and displays a final confirmation before writing the attendance record.

---

## 5. Project Structure

```text
FACE-detection/
│
├── .github/workflows/
│   └── ci.yml               # GitHub Actions CI (unit tests + Qdrant integration)
│
├── application/             # Orchestration layer
│   ├── controllers/         # AdminController, KioskController
│   ├── resources/           # ResourceContainer (shared DB, pipeline, camera lease)
│   ├── services/            # Attendance, Employee, Recognition, Report, System
│   └── workers/             # CameraWorker, RecognitionWorker, ReportWorker
│
├── core/                    # Core AI & storage layer
│   ├── __init__.py
│   ├── attendance_db.py
│   ├── attendance_session.py
│   ├── backup.py
│   ├── config.py
│   ├── face_detector.py
│   ├── face_recognizer.py
│   ├── font_utils.py
│   ├── logging_config.py
│   ├── liveness.py
│   ├── pipeline.py
│   ├── resource_monitor.py
│   ├── validation.py
│   ├── vector_store.py
│   └── vector_visualizer.py
│
├── ui/                      # PySide6 Desktop UI (Admin + Kiosk + Theme)
│   ├── admin/
│   ├── components/
│   ├── kiosk/
│   └── theme/
│
├── deployment/              # Phase 5: Qdrant Docker Compose
│   ├── docker-compose.yml
│   ├── .env.example
│   └── README.md
│
├── docs/                    # Phase 6: Operational & handover documentation
│   ├── installation.md
│   ├── architecture.md
│   ├── operations.md
│   ├── backup_restore.md
│   └── handover.md
│
├── evaluation/              # Offline evaluation & benchmarking
│   ├── analyze_similarity.py
│   ├── benchmark_models.py
│   ├── calculate_metrics.py
│   ├── evaluate_recognition.py
│   ├── select_threshold.py
│   └── README.md
│
├── scripts/
│   ├── admin_dashboard.py
│   ├── register_employee.py
│   ├── test_camera.py
│   └── visualize_pipeline.py
│
├── tests/                   # Unit, integration, and failure-mode tests
│
├── models/                  # Local runtime asset (git-ignored)
├── data/                    # Local runtime asset (git-ignored)
├── qdrant_storage/          # Local runtime asset (git-ignored)
├── backups/                 # Local runtime asset (git-ignored)
├── .env.example
├── .gitignore
├── requirements.txt
├── requirements-ui.txt
├── requirements-dev.txt
├── requirements-docker.txt
├── README.md
└── start.py
```

**Note:** This is a representative project structure. Model files, employee face data, databases and runtime storage are local runtime assets. They are intentionally excluded from the Git repository.

---

## 6. Requirements

### Hardware

- Windows computer.
- Webcam.
- CPU compatible with the installed Python and ONNX Runtime packages.
- Optional: DirectX 12 GPU for DirectML acceleration.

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

Install the full **v2.0 Desktop UI + backend** (recommended):

```bash
pip install -r requirements-ui.txt
```

*(For development & running `pytest`: `pip install -r requirements-dev.txt`. For CLI/legacy mode without PySide6: `pip install -r requirements.txt`.)*

### Step 4 – Prepare InsightFace models

Download and install the InsightFace `buffalo_l` model package according to the project's model configuration.

Ensure that the required ONNX model files are available in the directory expected by the application:

```text
models/models/buffalo_l/
```

Required model files include:

- `det_10g.onnx`
- `w600k_r50.onnx`

Additional model files should also be supplied if required by the configured InsightFace model package.

Download the anti-spoofing models (about 3.5 MB, verified by SHA-256):

```powershell
python scripts/download_antispoof.py
```

Without these files the application still runs, but only the head-turn challenge protects against spoofing.

### Optional – GPU acceleration on Windows (DirectML)

```powershell
pip uninstall -y onnxruntime
pip install -r requirements-directml.txt
python start.py --check
```

`Provider` should then show `Dml`. Do not keep `onnxruntime` and `onnxruntime-directml` installed together.

**Important:** The pretrained model weights are not included in this Git repository. Check the applicable model licensing terms before commercial deployment.

### Step 5 – Configure the environment

Prepare the environment variables required by the application.

Use `.env.example` as a configuration template if provided. Never commit actual credentials or secrets.

---

## 8. Running the Application

### Option A – v2.0 Enterprise Desktop UI (PySide6: Admin + Kiosk Camera)

```powershell
python -m ui.app
```

On first launch the application asks for an administrator password. It then opens in Kiosk mode, and the password is required each time you enter the admin area. To reset a forgotten password, delete `data/config/admin_auth.json` and restart.

Switch between **Admin Management** (Dashboard, Employees CRUD, Attendance History, CSV Reports, System Settings) and **Kiosk Attendance Camera** from the unified window.

### Option B – Quick CLI & Legacy Launcher (`start.py`)

Verify environment & active ONNX provider:

```powershell
python start.py --check
```

Open the lightweight legacy launcher:

```powershell
python start.py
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

Find one face registered under several IDs (the usual cause of the "Ambiguous" status):

```powershell
python start.py --check-duplicates
```

Open the legacy administration dashboard (no password, for local maintenance only):

```powershell
python start.py --dashboard
```

Visualize the recognition pipeline:

```powershell
python start.py --visualize
```

---

## 9. Employee Registration

The system provides an employee registration utility.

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

The system uses two separate data storage systems.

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

### Backup and Restore

The backup module provides SQLite database backup and restore operations.

Database validation includes:

- SQLite integrity check using `PRAGMA integrity_check`.
- Verification that the required `attendance` table exists.
- Validation of backup and restored database files.
- Temporary-file restoration before replacing the original database.
- Cleanup of temporary files when restoration fails.

**Important:** Stop the application before manually copying the Qdrant Local storage directory. Qdrant Local storage should not be treated as a hot-backup target while the camera application is running.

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

The system separates user interface processing from computationally intensive recognition tasks.

### Main Thread

Responsible for:

- User interface operations.
- Webcam display.
- User interaction.
- Priority Zone visualization.
- Attendance intent and confirmation.
- Attendance feedback.

### Worker Thread

Responsible for:

- Face detection.
- Face alignment.
- Embedding extraction.
- Vector similarity search.
- Recognition processing.

The worker publishes recognition results with their capture timestamps and sequence numbers. The main thread processes new results and controls the attendance session.

### Multi-Face Processing

Each detected face is processed independently.

An error during recognition of one face is isolated and reported without interrupting the processing of other faces in the same frame.

The Priority Zone Selector uses:

- A centered zone covering 40% of frame width and 55% of frame height.
- Bounding-box center inclusion.
- Largest eligible bounding-box area as the selection priority.
- Hysteresis and grace frames to reduce selection instability.

Bounding-box area is only an approximate proximity indicator and does not represent actual physical distance.

### GPU Acceleration

Inference runs on CPU by default. `DET_SIZE=320` is the default detector input; raise it to 480 or 640 if people stand far from the camera. ONNX Runtime DirectML can be installed for GPU inference on compatible Windows hardware.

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
- Restrict access to attendance records and administration functions.

The system is designed for local processing using local model files, Qdrant Local and SQLite. Network behavior should still be audited before making strict claims about zero outbound traffic.

The admin password protects the PySide6 application only. Anyone who can open a terminal or the project folder can still use the CLI scripts and read the data files.

The liveness challenge and passive anti-spoofing reduce photo and screen attacks but should not be considered a complete biometric security or anti-spoofing solution.

---

## 14. Current Limitations

The following areas require further validation or development:

- Recognition threshold calibration on independent datasets.
- Independent recognition accuracy evaluation.
- Production-grade presentation attack detection.
- Real-world multi-face camera testing.
- Multi-camera concurrency testing.
- Hardware-specific performance benchmarking.
- Production deployment hardening.
- Further access-control and security testing.

The current Priority Zone selection uses bounding-box geometry and does not guarantee that the selected employee is physically the closest person to the camera.

The attendance confirmation flow validates identity continuity and requires an explicit UI confirmation. However, a keyboard confirmation alone cannot cryptographically prove that the recognized employee personally initiated the action.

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
- [x] CHECK_IN / CHECK_OUT attendance operations.
- [x] GPU inference using DirectML.
- [x] Worker-thread processing architecture.

### Version 1.1.0 – Recognition Evaluation

- [x] Recognition evaluation module.
- [x] FAR, FRR, TAR and EER metrics.
- [x] ROC curve and score distribution visualization.
- [x] Evaluation independent of attendance processing.

### Version 1.2.0 – Basic Anti-Spoofing Demonstration

- [x] Experimental challenge-response liveness.
- [x] Head-turn challenges.
- [x] Face-distance challenge.
- [x] Challenge timeout.

### Version 1.3.0 – Attendance Logic and Data Integrity

- [x] Improved attendance state validation.
- [x] Duplicate attendance prevention.
- [x] Attendance data integrity improvements.

### Version 1.4.0 – Admin Dashboard and Reports

- [x] Tkinter administration dashboard.
- [x] Attendance search and filtering.
- [x] Date-range filtering.
- [x] Dashboard statistics.
- [x] Paginated attendance records.
- [x] CSV export.

### Version 1.5.0 – Testing, Logging, Backup and Stability

- [x] Automated stability tests.
- [x] Rotating application logs.
- [x] Resource monitoring.
- [x] SQLite backup and restore validation.
- [x] Improved worker exception handling.
- [x] Safer camera worker shutdown.

### Version 1.5.1 – Multi-Face Recognition and Intent-Based Attendance

- [x] Multi-face recognition processing.
- [x] Per-face error isolation.
- [x] Priority Zone selection.
- [x] Largest-face priority selection.
- [x] Selection hysteresis and grace frames.
- [x] Explicit CHECK_IN / CHECK_OUT intent.
- [x] Final attendance confirmation.
- [x] Face identity and bounding-box continuity validation.
- [x] Recognition result freshness validation.
- [x] Liveness validation bound to the selected employee.
- [x] Attendance cancellation on tracking loss or identity change.
- [x] Unit tests for multi-face and attendance session logic.

### Version 1.6.0 - Employee Management, Data Integrity and Testing Improvements

- [x] Improved employee registration and replacement workflows.
- [x] Added employee ID normalization and stricter validation.
- [x] Improved duplicate employee detection.
- [x] Added safer handling of partial vector write failures.
- [x] Improved employee UUID consistency checks.
- [x] Improved employee deletion and enrollment image cleanup.
- [x] Improved attendance session handling and data validation.
- [x] Expanded automated regression and fault-injection tests.
- [x] Improved Vietnamese text rendering and camera UI handling.
- [x] Improved error reporting for uncertain data states.

### Version 2.0.0 – Layered PySide6 Desktop UI, Security & Reliability Release (Changes vs v1.6.0)

#### Architecture & Desktop Application (Phases 0–4)
- [x] **Layered Architecture (`core/`, `application/`, `ui/`):** Separated backend services (`EmployeeService`, `AttendanceService`, `RecognitionService`, `ReportService`, `SystemService`) and centralized shared resources (`ResourceContainer` with exclusive camera lease and thread-safe Qdrant locking).
- [x] **Enterprise Desktop UI (PySide6, `python -m ui.app`):** Replaced legacy Tkinter/OpenCV scripts as the primary interface with a dark-themed Admin Dashboard (6 pages + async backend startup + non-blocking enrollment) and Kiosk attendance view (`CameraWorker` + `RecognitionWorker`).
- [x] **Generation-Based Crash-Safe Storage:** Atomic vector replacement (`employees` + `employees_meta`) with digest verification, cross-process file lock, and safe recovery instead of destructive in-place re-registration.

#### Security, Correctness & Performance Fixes vs v1.6.0
- [x] **Password-Protected Admin Area:** `scrypt`-hashed admin password prompt with temporary lockout after repeated failures (`auth_service.py`, `auth_dialog.py`).
- [x] **Hardened Anti-Spoofing & Liveness:** Replaced `MOVE_CLOSER` with a two-step randomized head-turn challenge (returning to center in between, temporary lock on repeated wrong turns) plus optional passive MiniFASNet anti-spoofing (`ANTISPOOF_ENABLED`, `ANTISPOOF_THRESHOLD`).
- [x] **Unflipped AI Inference & Liveness Grace Frames:** Feeds unflipped BGR frames to SCRFD/ArcFace (mirroring display + bounding boxes/landmarks only) and tolerates transient face drops without premature liveness resets.
- [x] **Stricter Enrollment Quality & Identity Integrity:** Rejects blurry photos (`core/face_quality.py`), rejects mismatched faces of different people under the same employee ID, blocks registering one face under two IDs, and provides a duplicate-face scan utility.
- [x] **Camera Resolution & Error Handling:** Applies configured `FRAME_WIDTH` × `FRAME_HEIGHT` (`1280×720`) on Kiosk camera open; propagates AI detector runtime failures instead of misreporting them as "no face".
- [x] **Attendance, Overnight Shift & Vietnamese Search Fixes:** Added `MAX_SHIFT_HOURS` / overnight shift handling so forgotten check-outs do not block the next morning; fixed Vietnamese case-insensitive search (`"Đức"`, `"đức"`, `"duc"`) in SQLite queries.
- [x] **Crash-Safe Backup & Restore:** Removes stale SQLite `-wal` / `-shm` sidecar files during restore and aborts backup cleanly when Cancel is clicked in folder selection.
- [x] **Responsive UI & Faster Matching:** Moved AI inference out of `qdrant_lock` so Admin UI stays responsive during enrollment; added recognition metadata snapshot cache, thread-safe Qdrant client locking, and lighter default detector input.

#### Infrastructure, Docker & Documentation (Phases 5–6)
- [x] **Docker Qdrant & Hardened CI:** Added Qdrant `v1.20.1` Docker Compose (`127.0.0.1` loopback-only binding, `/readyz` healthcheck) and GitHub Actions CI (`test` + live `qdrant-integration` + biometric-leak hygiene check).
- [x] **Complete Operations & Calibration Guides:** Updated installation, architecture, operations, backup/restore, Docker deployment, and threshold evaluation (`select_threshold.py`, `benchmark_models.py`) documentation.

**Testing status (v2.0.0):**
- **217 automated tests** (`214` offline unit/UI/failure tests + `3` live Qdrant `v1.20.1` server integration tests), verified locally and on GitHub Actions CI.

### Documentation (Phase 5 & Phase 6)

- [Installation Guide](docs/installation.md)
- [Architecture Overview](docs/architecture.md)
- [Operations & Troubleshooting](docs/operations.md)
- [Backup & Restore (SQLite + Qdrant)](docs/backup_restore.md)
- [Handover & Definition of Done](docs/handover.md)
- [Docker Qdrant Deployment](deployment/README.md)

### Future Development

- [ ] Independent recognition benchmark and threshold calibration.
- [ ] Measure anti-spoofing (APCER / BPCER) on the deployment camera.
- [ ] Real-world multi-face camera validation.
- [ ] Multi-camera support.
- [ ] Role-based access control.
- [ ] Production deployment and monitoring.
- [ ] Further security and privacy hardening.

---

## 16. Version

**Current Version:** v2.0.0  
**Release:** Layered PySide6 Desktop UI, Security & Correctness Fixes, Generation Storage & Docker Qdrant  
**Branch:** `main`  
**Repository:** https://github.com/DucTrong104/FACE-detection

---

## 17. License

The license for this repository and the licensing terms of third-party dependencies and pretrained model weights should be reviewed before redistribution or commercial deployment.

- **Pretrained InsightFace models** (`buffalo_l`, `buffalo_s`, etc.) are generally licensed for **non-commercial / academic research** purposes only. Do not assume that the project's source code license grants commercial or redistribution rights for pretrained weights.
- **Biometric data ethics:** Facial embeddings are sensitive biometric identifiers. Collect and process employee face data only with explicit informed consent, keep `SAVE_ENROLLMENT_IMAGES=false` by default, and enforce clear retention/deletion policies.

---

## 18. Author

**Face Recognition & Automated Attendance System**

GitHub: https://github.com/DucTrong104

---

<p align="center">
  <strong>Face Recognition & Automated Attendance System v2.0.0</strong>
  <br>
  AI-powered attendance automation.
</p>

---

## Recognition Evaluation (v1.1.0)

The `evaluation/` module supports independent face recognition evaluation, including:

- False Acceptance Rate (FAR).
- False Rejection Rate (FRR).
- True Acceptance Rate (TAR).
- Equal Error Rate (EER).
- Score distribution visualization.
- ROC curve analysis.

The evaluation module is designed to assess recognition performance independently of the attendance workflow.

See the detailed documentation at [evaluation/README.md](evaluation/README.md).

---

## Basic Anti-Spoofing – Liveness (v1.2.0 Experimental)

The system includes an experimental **Challenge-Response** mechanism in `core/liveness.py` before allowing attendance intent:

- Up to two random steps (`LIVENESS_STEPS`), each LEFT or RIGHT, returning to center in between.
- One step is enough when the MiniFASNet score is at least `LIVENESS_QUICK_SCORE` (0.8) in good light. A failed or abandoned attempt requires all steps for the next 30 seconds. Set it to 0 to always require all steps.
- A wrong turn fails the attempt; repeated mistakes lock the employee for a short time.
- Step timeout: 8 seconds.
- Suspicious attempts are flagged with a photo on the admin "Cảnh báo" page: a likely photo/screen at once, or more than `ALERT_AFTER_FAILURES` (3) failures. Photos stay on this machine in `data/alerts` and are deleted after `ALERT_KEEP_DAYS` (30).
- Passive score from MiniFASNet (`ANTISPOOF_ENABLED`, `ANTISPOOF_THRESHOLD`).
- Validation based on SCRFD five-point facial landmarks and bounding-box size.
- Liveness state is associated with the selected employee and face continuity.

**Limitations:** This is a basic experimental mechanism intended for demonstration purposes. It does not replace specialized anti-spoofing systems such as 3D, infrared or passive liveness detection. Real-world testing is required before evaluating its reliability.

Run automated tests (all modules in `tests/`):

```powershell
python -m pytest tests -v
```

---

## Multi-Face Recognition and Intent-Based Attendance (v1.5.1)

Version 1.5.1 introduces a new attendance interaction flow designed to reduce incorrect attendance attribution when multiple people appear in the camera frame.

### Priority Zone

- A fixed centered rectangle covering 40% of frame width and 55% of frame height.
- Only recognized faces whose bounding-box center falls inside the zone are eligible.
- The largest eligible face is prioritized.
- Hysteresis and grace frames reduce rapid switching between candidates.

### Attendance Interaction

1. The system detects and recognizes faces.
2. The Priority Zone Selector selects one eligible employee.
3. The selected employee completes the liveness challenge.
4. The user selects CHECK_IN or CHECK_OUT.
5. The system validates identity continuity and recognition freshness.
6. A final confirmation is displayed.
7. Attendance is recorded only after confirmation.

Pending attendance is cancelled when the selected face disappears, tracking continuity is lost, or the recognized identity changes.

### Test Results

The v1.5.1 unit test suite includes tests for:

- Multi-face error isolation.
- Priority Zone geometry and selection.
- Selection hysteresis and grace frames.
- Explicit attendance intent.
- CHECK_IN and CHECK_OUT validation.
- Duplicate attendance prevention.
- Face continuity and tracking loss.
- Recognition result freshness.
- Liveness identity and bounding-box validation.
- Database error handling.

**Latest reported result (v2.0.0):** 217 automated tests passed (`pytest tests -v`), plus GitHub Actions CI verification.

Hardware-level multi-face camera validation and real-dataset FAR/FRR/EER benchmark reporting remain recommended for deployment sign-off.
