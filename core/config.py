"""
Quản lý cấu hình toàn bộ hệ thống từ file .env
"""

import os
from pathlib import Path

import onnxruntime as ort
from dotenv import load_dotenv

# Thư mục gốc dự án, tính từ vị trí file này (core/config.py → ..).
BASE_DIR = Path(__file__).resolve().parent.parent

# Đọc .env ở thư mục gốc dự án thay vì phụ thuộc thư mục hiện tại (CWD).
load_dotenv(BASE_DIR / ".env")


def _project_path(value: str) -> str:
    """
    Chuyển đường dẫn tương đối trong .env thành tuyệt đối theo BASE_DIR.
    Đường dẫn tuyệt đối do người dùng cấu hình được giữ nguyên.
    """
    p = Path(value)
    return str(p if p.is_absolute() else (BASE_DIR / p).resolve())


def _resolve_providers() -> list:
    """
    Tự động chọn execution provider tốt nhất có sẵn.

    Thứ tự ưu tiên:
      1. CUDAExecutionProvider    — NVIDIA GPU
      2. DmlExecutionProvider     — AMD / Intel GPU qua DirectML (Windows)
      3. CPUExecutionProvider     — fallback CPU

    Biến môi trường FORCE_PROVIDER cho phép override thủ công:
      FORCE_PROVIDER=CPU   → chỉ dùng CPU
      FORCE_PROVIDER=CUDA  → chỉ dùng CUDA
      FORCE_PROVIDER=DML   → chỉ dùng DirectML
    """
    force = os.getenv("FORCE_PROVIDER", "").upper()
    available = ort.get_available_providers()

    if force == "CPU":
        return ["CPUExecutionProvider"]
    if force == "CUDA" and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if force == "DML" and "DmlExecutionProvider" in available:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]

    # Tự động chọn
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if "DmlExecutionProvider" in available:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _ctx_id_from_providers(providers: list) -> int:
    """
    InsightFace dùng ctx_id để chọn backend:
      ctx_id >= 0  → GPU (CUDA index)
      ctx_id = -1  → CPU
    Với DirectML, InsightFace vẫn nhận ctx_id=0 nhưng provider được
    override qua allowed_providers — ctx_id chỉ ảnh hưởng CUDA.
    """
    if "CPUExecutionProvider" == providers[0]:
        return -1
    return 0


class Config:
    # --- Qdrant ---
    QDRANT_HOST: str        = os.getenv("QDRANT_HOST", "localhost")
    QDRANT_PORT: int        = int(os.getenv("QDRANT_PORT", 6333))
    QDRANT_COLLECTION: str  = os.getenv("QDRANT_COLLECTION", "employees")
    QDRANT_MODE: str        = os.getenv("QDRANT_MODE", "local")
    QDRANT_LOCAL_PATH: str  = _project_path(os.getenv("QDRANT_LOCAL_PATH", "qdrant_storage"))

    # --- InsightFace / ONNX Runtime ---
    INSIGHTFACE_MODEL: str  = os.getenv("INSIGHTFACE_MODEL", "buffalo_l")
    MODEL_DIR: str          = _project_path(os.getenv("MODEL_DIR", "models"))

    # Số chiều embedding mong đợi của model ArcFace (buffalo_l/buffalo_s = 512).
    EMBEDDING_DIM: int      = int(os.getenv("EMBEDDING_DIM", 512))

    # --- Thư mục dữ liệu / log ---
    DATA_DIR: str           = _project_path(os.getenv("DATA_DIR", "data"))
    LOGS_DIR: str           = _project_path(os.getenv("LOGS_DIR", "logs"))

    # --- Đăng ký nhân viên ---
    # Mặc định KHÔNG lưu ảnh thô sinh trắc học ra đĩa trừ khi được bật tường minh.
    SAVE_ENROLLMENT_IMAGES: bool = os.getenv("SAVE_ENROLLMENT_IMAGES", "false").strip().lower() in (
        "1", "true", "yes", "on"
    )
    # Ngưỡng điểm phát hiện khuôn mặt thống nhất cho cả hiển thị hướng dẫn và chụp mẫu.
    ENROLL_MIN_FACE_SCORE: float = float(os.getenv("ENROLL_MIN_FACE_SCORE", 0.6))
    # Ngưỡng cosine similarity tối đa giữa các mẫu đăng ký của cùng 1 người để buộc đổi góc mặt.
    ENROLL_MAX_SAMPLE_SIMILARITY: float = float(os.getenv("ENROLL_MAX_SAMPLE_SIMILARITY", 0.92))

    # Provider được tự động resolve — GPU nếu có, fallback CPU
    PROVIDERS: list         = _resolve_providers()
    CTX_ID: int             = _ctx_id_from_providers(PROVIDERS)

    # Provider chính đang dùng (để log)
    ACTIVE_PROVIDER: str    = PROVIDERS[0].replace("ExecutionProvider", "")

    # --- Recognition ---
    # Ngưỡng nên được hiệu chỉnh trên tập validation bằng evaluation/select_threshold.py.
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", 0.5))
    TOP_K: int              = int(os.getenv("TOP_K", 5))
    # Khoảng cách similarity tối thiểu giữa ứng viên số 1 và người khác đứng thứ 2.
    AMBIGUITY_GAP: float    = float(os.getenv("AMBIGUITY_GAP", 0.05))

    # --- Camera ---
    CAMERA_SOURCE           = os.getenv("CAMERA_SOURCE", "0")
    CAMERA_SOURCE           = int(CAMERA_SOURCE) if CAMERA_SOURCE.isdigit() else CAMERA_SOURCE
    FRAME_WIDTH: int        = int(os.getenv("FRAME_WIDTH", 1280))
    FRAME_HEIGHT: int       = int(os.getenv("FRAME_HEIGHT", 720))

    # --- Detection ---
    DET_SIZE: int           = int(os.getenv("DET_SIZE", 640))
    DET_THRESH: float       = float(os.getenv("DET_THRESH", 0.5))


config = Config()
