"""
Quản lý cấu hình toàn bộ hệ thống từ file .env
"""

import ntpath
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, Mapping, Optional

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


def _resolve_with_base(env_value: str, default_path: Path) -> str:
    if env_value and env_value.strip():
        return _project_path(env_value.strip())
    return str(default_path.resolve())


def resolve_data_dir(
    env: Optional[Mapping[str, str]] = None,
    is_frozen: Optional[bool] = None,
    platform_name: Optional[str] = None,
    docker_env_exists: Optional[bool] = None,
) -> Path:
    """
    Xác định thư mục dữ liệu có thể ghi (DATA_DIR) theo thứ tự ưu tiên:
      1. OLPAI_DATA_DIR (hoặc DATA_DIR để tương thích ngược)
      2. Windows packaged mode (sys.frozen): %LOCALAPPDATA%\\OLPAI
      3. Docker mode (OLPAI_ENV=docker hoặc /.dockerenv): /app/data
      4. Development mode: <BASE_DIR>/data
    """
    env_map = os.environ if env is None else env
    frozen = getattr(sys, "frozen", False) if is_frozen is None else is_frozen
    plat = os.name if platform_name is None else platform_name
    in_docker = Path("/.dockerenv").exists() if docker_env_exists is None else docker_env_exists

    explicit = (env_map.get("OLPAI_DATA_DIR") or env_map.get("DATA_DIR") or "").strip()
    if explicit:
        p = Path(explicit)
        is_abs = p.is_absolute() or (plat == "nt" and ntpath.isabs(explicit))
        return p if is_abs else (BASE_DIR / p).resolve()

    if frozen and plat == "nt":
        local_app = (env_map.get("LOCALAPPDATA") or "").strip()
        if local_app:
            return Path(local_app) / "OLPAI"

    if (env_map.get("OLPAI_ENV") or "").strip().lower() == "docker" or in_docker:
        return Path("/app/data")

    return (BASE_DIR / "data").resolve()


def _is_isolated_data_mode(env: Optional[Mapping[str, str]] = None) -> bool:
    env_map = os.environ if env is None else env
    return bool(
        (env_map.get("OLPAI_DATA_DIR") or "").strip()
        or getattr(sys, "frozen", False)
        or (env_map.get("OLPAI_ENV") or "").strip().lower() == "docker"
        or Path("/.dockerenv").exists()
    )


def ensure_dir_writable(path: Path) -> None:
    """Tạo thư mục nếu chưa có và kiểm tra quyền ghi mà không xóa dữ liệu cũ."""
    path.mkdir(parents=True, exist_ok=True)
    fd, probe_path = tempfile.mkstemp(prefix=".olpai_write_test_", dir=str(path))
    try:
        os.write(fd, b"ok")
    finally:
        os.close(fd)
        try:
            os.remove(probe_path)
        except OSError:
            pass


def ensure_writable_data_dirs(cfg: Optional["Config"] = None) -> Dict[str, str]:
    """Kiểm tra quyền ghi các thư mục dữ liệu khi khởi động (không chạm dữ liệu hiện có)."""
    target = config if cfg is None else cfg
    dirs = {
        "data_dir": Path(target.DATA_DIR),
        "sqlite_dir": Path(target.SQLITE_DB_PATH).parent,
        "backups_dir": Path(target.BACKUPS_DIR),
        "logs_dir": Path(target.LOGS_DIR),
        "config_dir": Path(target.CONFIG_DIR),
    }
    if target.QDRANT_MODE.lower() == "local":
        dirs["qdrant_local_path"] = Path(target.QDRANT_LOCAL_PATH)
    for p in dirs.values():
        ensure_dir_writable(p)
    return {k: str(v) for k, v in dirs.items()}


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
    # --- Thư mục dữ liệu / log / cấu hình (quản lý tập trung qua OLPAI_DATA_DIR) ---
    _DATA_PATH: Path        = resolve_data_dir()
    _ISOLATED_DATA: bool    = _is_isolated_data_mode()
    DATA_DIR: str           = str(_DATA_PATH)
    SQLITE_DB_PATH: str     = _resolve_with_base(os.getenv("SQLITE_DB_PATH", ""), _DATA_PATH / "attendance.db")
    BACKUPS_DIR: str        = _resolve_with_base(os.getenv("BACKUPS_DIR", ""), _DATA_PATH / "backups")
    CONFIG_DIR: str         = _resolve_with_base(os.getenv("CONFIG_DIR", ""), _DATA_PATH / "config")
    LOGS_DIR: str           = _resolve_with_base(
        os.getenv("LOGS_DIR", ""),
        (_DATA_PATH / "logs") if _ISOLATED_DATA else (BASE_DIR / "logs"),
    )

    # --- Qdrant ---
    QDRANT_HOST: str        = os.getenv("QDRANT_HOST", "localhost")
    QDRANT_PORT: int        = int(os.getenv("QDRANT_PORT", 6333))
    QDRANT_URL: str         = os.getenv("QDRANT_URL", "").strip()
    QDRANT_API_KEY: Optional[str] = os.getenv("QDRANT_API_KEY", "").strip() or None
    QDRANT_TIMEOUT: float   = float(os.getenv("QDRANT_TIMEOUT", 10.0))
    QDRANT_COLLECTION: str  = os.getenv("QDRANT_COLLECTION", "employees")
    QDRANT_MODE: str        = os.getenv("QDRANT_MODE", "local")
    QDRANT_LOCAL_PATH: str  = _resolve_with_base(
        os.getenv("QDRANT_LOCAL_PATH", ""),
        (_DATA_PATH / "qdrant_storage") if _ISOLATED_DATA else (BASE_DIR / "qdrant_storage"),
    )

    # --- InsightFace / ONNX Runtime (read-only assets, tách khỏi DATA_DIR) ---
    INSIGHTFACE_MODEL: str  = os.getenv("INSIGHTFACE_MODEL", "buffalo_l")
    MODEL_DIR: str          = _project_path(os.getenv("MODEL_DIR", "models"))

    # Số chiều embedding mong đợi của model ArcFace (buffalo_l/buffalo_s = 512).
    EMBEDDING_DIM: int      = int(os.getenv("EMBEDDING_DIM", 512))

    # --- Đăng ký nhân viên ---
    # Mặc định KHÔNG lưu ảnh thô sinh trắc học ra đĩa trừ khi được bật tường minh.
    SAVE_ENROLLMENT_IMAGES: bool = os.getenv("SAVE_ENROLLMENT_IMAGES", "false").strip().lower() in (
        "1", "true", "yes", "on"
    )
    # Ngưỡng điểm phát hiện khuôn mặt thống nhất cho cả hiển thị hướng dẫn và chụp mẫu.
    ENROLL_MIN_FACE_SCORE: float = float(os.getenv("ENROLL_MIN_FACE_SCORE", 0.6))
    # Ngưỡng cosine similarity tối đa giữa các mẫu đăng ký của cùng 1 người để buộc đổi góc mặt.
    ENROLL_MAX_SAMPLE_SIMILARITY: float = float(os.getenv("ENROLL_MAX_SAMPLE_SIMILARITY", 0.92))

    # Độ nét tối thiểu của mẫu đăng ký (0 = tắt); chỉ nhằm loại ảnh mờ nặng.
    ENROLL_MIN_SHARPNESS: float = float(os.getenv("ENROLL_MIN_SHARPNESS", 12.0))
    # Các ảnh đăng ký chung một mã phải giống nhau ít nhất mức này, nếu không là ảnh của nhiều người.
    ENROLL_MIN_SAMPLE_CONSISTENCY: float = float(os.getenv("ENROLL_MIN_SAMPLE_CONSISTENCY", 0.3))

    # Tạo thêm mẫu đeo khẩu trang từ ảnh nhìn thẳng khi đăng ký
    ENROLL_MASK_SAMPLES: bool = os.getenv("ENROLL_MASK_SAMPLES", "true").strip().lower() in ("1", "true", "yes", "on")

    # --- Chấm công ---
    # Phiên mở lâu hơn mức này được coi là quên check-out (không phải ca qua đêm).
    MAX_SHIFT_HOURS: float  = float(os.getenv("MAX_SHIFT_HOURS", 12))
    # Số giây tối thiểu giữa hai lần chấm công của cùng một người
    ATTENDANCE_COOLDOWN_SEC: int = max(1, int(os.getenv("ATTENDANCE_COOLDOWN_SEC", 300)))
    # true: tự chọn vào/ra và ghi ngay sau khi xác thực người thật; false: phải bấm nút và xác nhận
    AUTO_ATTENDANCE: bool   = os.getenv("AUTO_ATTENDANCE", "true").strip().lower() in ("1", "true", "yes", "on")

    # --- Chống giả mạo ---
    # Số lần quay đầu ngẫu nhiên liên tiếp phải làm đúng.
    LIVENESS_STEPS: int     = max(1, int(os.getenv("LIVENESS_STEPS", 2)))
    # Điểm người thật từ mức này trở lên chỉ cần quay một lần; 0 = luôn quay đủ LIVENESS_STEPS lần
    LIVENESS_QUICK_SCORE: float = float(os.getenv("LIVENESS_QUICK_SCORE", 0.8))
    # true: chặn video quay sẵn chặt hơn (phải đứng yên trước khi quay), mỗi lượt chậm thêm khoảng 0,7 giây
    LIVENESS_GUARD: bool = os.getenv("LIVENESS_GUARD", "false").strip().lower() in ("1", "true", "yes", "on")
    # Thời gian cho mỗi hướng quay; máy chạy CPU yếu cần nhiều hơn
    LIVENESS_TIMEOUT_SEC: float = max(3.0, float(os.getenv("LIVENESS_TIMEOUT_SEC", 12)))
    ANTISPOOF_ENABLED: bool = os.getenv("ANTISPOOF_ENABLED", "true").strip().lower() in (
        "1", "true", "yes", "on"
    )
    ANTISPOOF_THRESHOLD: float = float(os.getenv("ANTISPOOF_THRESHOLD", 0.5))
    # Phát hiện thiết bị giả mạo (điện thoại/laptop/TV/sách) chồng lấn lên khuôn mặt
    SPOOF_DEVICE_ENABLED: bool = os.getenv("SPOOF_DEVICE_ENABLED", "true").strip().lower() in (
        "1", "true", "yes", "on"
    )
    SPOOF_DEVICE_MODEL: str = os.getenv("SPOOF_DEVICE_MODEL", "yolov8n.onnx").strip() or "yolov8n.onnx"
    SPOOF_DEVICE_CONF_THRESHOLD: float = float(os.getenv("SPOOF_DEVICE_CONF_THRESHOLD", 0.20))
    SPOOF_DEVICE_IOA_THRESHOLD: float = float(os.getenv("SPOOF_DEVICE_IOA_THRESHOLD", 0.30))
    SPOOF_DEVICE_INTERVAL_SEC: float = max(0.0, float(os.getenv("SPOOF_DEVICE_INTERVAL_SEC", 0.20)))

    # --- Cảnh báo chấm công (gắn cờ và lưu ảnh lượt đáng ngờ) ---
    ALERTS_ENABLED: bool = os.getenv("ALERTS_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
    # Thất bại QUÁ số lần này thì gắn cờ
    ALERT_AFTER_FAILURES: int = max(0, int(os.getenv("ALERT_AFTER_FAILURES", 3)))
    ALERT_KEEP_DAYS: int = max(1, int(os.getenv("ALERT_KEEP_DAYS", 30)))

    # --- Tối ưu phòng tối / ánh sáng yếu ---
    LOW_LIGHT_ENHANCE_ENABLED: bool = os.getenv("LOW_LIGHT_ENHANCE_ENABLED", "true").strip().lower() in (
        "1", "true", "yes", "on"
    )
    LOW_LIGHT_LUMA_THRESHOLD: float = float(os.getenv("LOW_LIGHT_LUMA_THRESHOLD", 68.0))
    TOO_DARK_LUMA_THRESHOLD: float = float(os.getenv("TOO_DARK_LUMA_THRESHOLD", 18.0))
    LOW_LIGHT_TARGET_LUMA: float = float(os.getenv("LOW_LIGHT_TARGET_LUMA", 105.0))
    LOW_LIGHT_CLAHE_CLIP: float = float(os.getenv("LOW_LIGHT_CLAHE_CLIP", 1.8))
    KIOSK_FILL_LIGHT_AUTO: bool = os.getenv("KIOSK_FILL_LIGHT_AUTO", "true").strip().lower() in (
        "1", "true", "yes", "on"
    )

    # --- Đồng bộ với máy chủ trung tâm (docs/central_sync.md) ---
    SYNC_ENABLED: bool      = os.getenv("SYNC_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
    SYNC_SERVER_URL: str    = os.getenv("SYNC_SERVER_URL", "").strip().rstrip("/")
    SYNC_DEVICE_TOKEN: str  = os.getenv("SYNC_DEVICE_TOKEN", "").strip()
    # Chứng chỉ gốc nội bộ của máy chủ (root.crt); để trống nếu dùng chứng chỉ công khai
    SYNC_CA_FILE: str       = _project_path(os.environ["SYNC_CA_FILE"].strip()) if (
        os.getenv("SYNC_CA_FILE") or ""
    ).strip() else ""
    SYNC_INTERVAL_SEC: float = float(os.getenv("SYNC_INTERVAL_SEC", 10))
    # Chỉ bật khi thử nghiệm: cho phép gửi token và dữ liệu khuôn mặt qua HTTP không mã hóa
    SYNC_ALLOW_INSECURE_HTTP: bool = os.getenv("SYNC_ALLOW_INSECURE_HTTP", "false").strip().lower() in (
        "1", "true", "yes", "on"
    )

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
    # 320 nhanh hơn 640 khoảng 3-4 lần trên CPU và vẫn bắt tốt khuôn mặt >= 60px của kiosk.
    # Tăng lên 480/640 nếu cần nhận diện người đứng xa.
    DET_SIZE: int           = int(os.getenv("DET_SIZE", 320))
    DET_THRESH: float       = float(os.getenv("DET_THRESH", 0.5))


config = Config()
