"""
Chống giả mạo thụ động bằng MiniFASNet (Silent-Face-Anti-Spoofing, Apache-2.0).

Hai model nhỏ (~1.7 MB/model) nhìn khuôn mặt ở hai tỉ lệ cắt 2.7x và 4.0x, trả về xác suất
khuôn mặt là NGƯỜI THẬT. Kết quả bổ sung cho thử thách quay đầu trong core/liveness.py.

Tải model:  python scripts/download_antispoof.py
"""

import threading
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from loguru import logger

from core.config import config

# (tên file, tỉ lệ cắt quanh khuôn mặt)
MODEL_SPECS: Tuple[Tuple[str, float], ...] = (
    ("MiniFASNetV2.onnx", 2.7),
    ("MiniFASNetV1SE.onnx", 4.0),
)
INPUT_SIZE = (80, 80)
REAL_CLASS_INDEX = 1


def antispoof_model_dir() -> Path:
    return Path(config.MODEL_DIR) / "antispoof"


def crop_with_context(image: np.ndarray, bbox, scale: float) -> np.ndarray:
    """Cắt khuôn mặt kèm bối cảnh xung quanh, trượt khung vào trong khi chạm mép ảnh."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    scale = min((h - 1) / bh, (w - 1) / bw, scale)
    nw, nh = bw * scale, bh * scale
    left = min(max(0.0, (x1 + x2 - nw) / 2.0), w - 1 - nw)
    top = min(max(0.0, (y1 + y2 - nh) / 2.0), h - 1 - nh)
    left, top = max(0.0, left), max(0.0, top)
    patch = image[int(top):int(top + nh) + 1, int(left):int(left + nw) + 1]
    return cv2.resize(patch, INPUT_SIZE)


class AntiSpoofDetector:
    """Ước lượng xác suất người thật. `available=False` khi bị tắt hoặc thiếu file model."""

    def __init__(self, model_dir: Optional[Path] = None):
        self._model_dir = Path(model_dir) if model_dir is not None else antispoof_model_dir()
        self._sessions: List[Tuple[object, str, float]] = []
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return bool(self._sessions)

    def initialize(self) -> bool:
        if self._sessions:
            return True
        if not config.ANTISPOOF_ENABLED:
            logger.warning("Chống giả mạo thụ động đang TẮT (ANTISPOOF_ENABLED=false).")
            return False
        missing = [name for name, _ in MODEL_SPECS if not (self._model_dir / name).is_file()]
        if missing:
            logger.warning(
                f"Thiếu model chống giả mạo {missing} trong {self._model_dir}; chỉ còn thử thách quay đầu. "
                f"Chạy: python scripts/download_antispoof.py"
            )
            return False

        import onnxruntime as ort

        # Model rất nhỏ: chạy CPU để không tranh GPU với SCRFD/ArcFace.
        sessions = []
        for name, scale in MODEL_SPECS:
            sess = ort.InferenceSession(str(self._model_dir / name), providers=["CPUExecutionProvider"])
            sessions.append((sess, sess.get_inputs()[0].name, scale))
        self._sessions = sessions
        logger.success(f"Chống giả mạo thụ động sẵn sàng | ngưỡng người thật={config.ANTISPOOF_THRESHOLD}")
        return True

    def real_score(self, frame_bgr: np.ndarray, bbox) -> Optional[float]:
        """Xác suất người thật [0, 1] (trung bình 2 model); None khi model không khả dụng."""
        if not self._sessions:
            return None
        scores = []
        with self._lock:
            for sess, input_name, scale in self._sessions:
                patch = crop_with_context(frame_bgr, bbox, scale).astype(np.float32)
                logits = sess.run(None, {input_name: patch.transpose(2, 0, 1)[None]})[0][0]
                exp = np.exp(logits - np.max(logits))
                scores.append(float(exp[REAL_CLASS_INDEX] / exp.sum()))
        return float(np.mean(scores))
