"""
Tạo ảnh đeo khẩu trang từ ảnh đăng ký, để người đeo khẩu trang vẫn khớp với mẫu của chính họ
mà không phải hạ ngưỡng nhận diện.
"""

from typing import Optional

import cv2
import numpy as np

_MASK_COLOR = (210, 180, 120)  # BGR, xanh y tế
_FOLD_COLOR = (178, 153, 102)

# Đường viền khẩu trang theo hệ trục khuôn mặt: ngang tính bằng khoảng cách hai mắt,
# dọc tính bằng khoảng cách từ mắt đến miệng
_OUTLINE = (
    (-0.95, 0.42), (-0.35, 0.36), (0.0, 0.30), (0.35, 0.36), (0.95, 0.42),
    (0.85, 1.20), (0.45, 1.62), (0.0, 1.75), (-0.45, 1.62), (-0.85, 1.20),
)


def add_synthetic_mask(image: np.ndarray, landmarks: np.ndarray) -> Optional[np.ndarray]:
    """Vẽ khẩu trang lên bản sao của ảnh. Trả về None nếu 5 điểm mốc không dùng được."""
    points = np.asarray(landmarks, dtype=float)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        return None
    left_eye, right_eye, _nose, left_mouth, right_mouth = points
    eyes = (left_eye + right_eye) / 2
    across = right_eye - left_eye
    down = (left_mouth + right_mouth) / 2 - eyes
    if np.linalg.norm(across) < 5 or np.linalg.norm(down) < 5:
        return None

    unit = across / np.linalg.norm(across)

    def place(x: float, y: float) -> np.ndarray:
        return eyes + unit * x * np.linalg.norm(across) + down * y

    out = image.copy()
    cv2.fillPoly(out, [np.int32([place(x, y) for x, y in _OUTLINE])], _MASK_COLOR, cv2.LINE_AA)
    thickness = max(1, int(np.linalg.norm(across) * 0.02))
    for y in (0.75, 1.0, 1.25):
        start, end = np.int32(place(-0.8, y)).tolist(), np.int32(place(0.8, y)).tolist()
        cv2.line(out, start, end, _FOLD_COLOR, thickness, cv2.LINE_AA)
    return out
