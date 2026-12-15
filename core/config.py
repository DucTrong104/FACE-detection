"""
Quản lý cấu hình toàn bộ hệ thống từ file .env
"""

import os
from pathlib import Path

import onnxruntime as ort
from dotenv import load_dotenv

# [ADD] Thư mục gốc dự án, tính từ vị trí file này (core/config.py → ..).
# Lý do: trước đây mọi đường dẫn (./qdrant_storage, ./models, ../data, ../logs)
# phụ thuộc thư mục đang đứng khi chạy lệnh (CWD). Chạy từ thư mục khác sẽ tạo
# DB/model/ảnh ở chỗ lạ ngoài dự án. Neo về BASE_DIR giúp chạy ở đâu cũng đúng.
BASE_DIR = Path(__file__).resolve().parent.parent

# [FIX] Đọc .env ở thư mục gốc dự án thay vì CWD (cùng lý do như trên).
load_dotenv(BASE_DIR / ".env")


def _project_path(value: str) -> str:
    """
    [ADD] Chuyển đường dẫn tương đối trong .env thành tuyệt đối theo BASE_DIR.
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
    # [FIX] Neo về BASE_DIR để không tạo DB rỗng mới khi chạy từ thư mục khác
    # (trước đây "mất" nhân viên chỉ vì đổi CWD).
    QDRANT_LOCAL_PATH: str  = _project_path(os.getenv("QDRANT_LOCAL_PATH", "qdrant_storage"))

    # --- InsightFace / ONNX Runtime ---
    INSIGHTFACE_MODEL: str  = os.getenv("INSIGHTFACE_MODEL", "buffalo_l")
    # [FIX] Neo về BASE_DIR để không tải lại model (~300MB) mỗi khi đổi CWD.
    MODEL_DIR: str          = _project_path(os.getenv("MODEL_DIR", "models"))

    # [ADD] Số chiều embedding mong đợi của model ArcFace (buffalo_l/buffalo_s = 512).
    # Dùng để kiểm tra collection Qdrant và từng vector trước khi ghi.
    EMBEDDING_DIM: int      = int(os.getenv("EMBEDDING_DIM", 512))

    # --- Thư mục dữ liệu / log ---
    # [ADD] Thay cho các chuỗi "../data", "../logs" rải rác trong scripts/,
    # vốn ghi file RA NGOÀI dự án khi chạy từ thư mục gốc.
    DATA_DIR: str           = _project_path(os.getenv("DATA_DIR", "data"))
    LOGS_DIR: str           = _project_path(os.getenv("LOGS_DIR", "logs"))

    # --- Đăng ký nhân viên ---
    # [NOTE] Định dạng mã nhân viên được kiểm tra trong core/validation.py
    # (đọc biến môi trường EMPLOYEE_ID_PATTERN, mặc định ^[A-Za-z0-9_-]{1,32}$).
    # Đặt ở module riêng để start.py/test import nhanh, không kéo theo model.

    # Provider được tự động resolve — GPU nếu có, fallback CPU
    PROVIDERS: list         = _resolve_providers()
    CTX_ID: int             = _ctx_id_from_providers(PROVIDERS)

    # Provider chính đang dùng (để log)
    ACTIVE_PROVIDER: str    = PROVIDERS[0].replace("ExecutionProvider", "")

    # --- Recognition ---
    # [NOTE] 0.5 là giá trị khởi điểm. Ngưỡng nên được chọn có căn cứ bằng
    # evaluation/select_threshold.py trên tập validation rồi ghi vào .env
    # (SIMILARITY_THRESHOLD=...), không đặt tay.
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", 0.5))
    TOP_K: int              = int(os.getenv("TOP_K", 5))
    # [ADD] Khoảng cách similarity tối thiểu giữa người đứng đầu và người thứ 2
    # (khác người) để chấp nhận kết quả. Trước đây hard-code 0.05 trong vector_store.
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
