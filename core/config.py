"""
Quản lý cấu hình toàn bộ hệ thống từ file .env
"""

import os
import onnxruntime as ort
from dotenv import load_dotenv

load_dotenv()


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
    QDRANT_LOCAL_PATH: str  = os.getenv("QDRANT_LOCAL_PATH", "./qdrant_storage")

    # --- InsightFace / ONNX Runtime ---
    INSIGHTFACE_MODEL: str  = os.getenv("INSIGHTFACE_MODEL", "buffalo_l")
    MODEL_DIR: str          = os.getenv("MODEL_DIR", "./models")

    # Provider được tự động resolve — GPU nếu có, fallback CPU
    PROVIDERS: list         = _resolve_providers()
    CTX_ID: int             = _ctx_id_from_providers(PROVIDERS)

    # Provider chính đang dùng (để log)
    ACTIVE_PROVIDER: str    = PROVIDERS[0].replace("ExecutionProvider", "")

    # --- Recognition ---
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", 0.5))
    TOP_K: int              = int(os.getenv("TOP_K", 5))

    # --- Camera ---
    CAMERA_SOURCE           = os.getenv("CAMERA_SOURCE", "0")
    CAMERA_SOURCE           = int(CAMERA_SOURCE) if CAMERA_SOURCE.isdigit() else CAMERA_SOURCE
    FRAME_WIDTH: int        = int(os.getenv("FRAME_WIDTH", 1280))
    FRAME_HEIGHT: int       = int(os.getenv("FRAME_HEIGHT", 720))

    # --- Detection ---
    DET_SIZE: int           = int(os.getenv("DET_SIZE", 640))
    DET_THRESH: float       = float(os.getenv("DET_THRESH", 0.5))


config = Config()
