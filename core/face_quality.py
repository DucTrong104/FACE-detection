"""
Kiểm tra chất lượng mẫu khi đăng ký khuôn mặt (không phụ thuộc InsightFace/Qdrant):
  - độ nét của ảnh khuôn mặt đã căn chỉnh 112x112
  - ánh sáng trên khuôn mặt: quá tối, quá gắt hoặc ngược sáng
  - các mẫu dưới cùng một mã có thuộc về cùng một người hay không
"""

from typing import List, Optional

import cv2
import numpy as np

# Độ tương phản chuẩn dùng để độ nét không phụ thuộc ảnh sáng hay tối.
_REFERENCE_STD = 50.0


def face_sharpness(aligned_face: object) -> Optional[float]:
    """
    Độ nét = phương sai Laplacian sau khi chuẩn hóa tương phản. Càng cao càng nét.
    Trả về None khi đầu vào không phải ảnh hoặc là ảnh phẳng (không đo được).
    """
    if not isinstance(aligned_face, np.ndarray) or aligned_face.size == 0:
        return None
    gray = aligned_face if aligned_face.ndim == 2 else cv2.cvtColor(aligned_face, cv2.COLOR_BGR2GRAY)
    std = float(gray.std())
    if std < 1.0:
        return None
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Chặn trên hệ số bù để không khuếch đại nhiễu của ảnh gần như phẳng
    return lap_var * min((_REFERENCE_STD / std) ** 2, 10.0)


def count_identity_groups(embeddings: List[np.ndarray], min_similarity: float) -> int:
    """
    Đếm số nhóm người trong các mẫu: hai mẫu cùng nhóm nếu cosine >= `min_similarity`
    (nối bắc cầu, nên ảnh trái – thẳng – phải của một người vẫn là một nhóm).
    """
    n = len(embeddings)
    if n <= 1:
        return n
    mat = np.stack([np.asarray(e, dtype=np.float32).reshape(-1) for e in embeddings])
    mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)
    linked = (mat @ mat.T) >= min_similarity

    unseen = set(range(n))
    groups = 0
    while unseen:
        groups += 1
        stack = [unseen.pop()]
        while stack:
            cur = stack.pop()
            neighbours = [j for j in unseen if linked[cur, j]]
            unseen.difference_update(neighbours)
            stack.extend(neighbours)
    return groups


# Ngưỡng ánh sáng (thang xám 0-255), đo trên vùng mắt và má của ảnh đã căn chỉnh
DARK_FACE = 50.0
DARK_FRAME = 40.0
BACKLIT_FRAME = 110.0
BURNT_LEVEL = 245
BURNT_RATIO = 0.6


def lighting_issue(frame: object, aligned_face: object = None) -> str:
    """
    Trả về "dark" (quá tối), "bright" (quá gắt), "backlit" (ngược sáng) hoặc "" nếu ánh sáng ổn.
    Ưu tiên đo trên khuôn mặt; chưa thấy khuôn mặt thì đo cả khung hình.
    """
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.size == 0:
        return ""
    # Lấy mẫu thưa là đủ để biết độ sáng chung và gần như không tốn thời gian
    scene = cv2.cvtColor(np.ascontiguousarray(frame[::8, ::8]), cv2.COLOR_BGR2GRAY)
    if isinstance(aligned_face, np.ndarray) and aligned_face.shape[:2] == (112, 112):
        region = aligned_face[20:60, 22:90]
        face = region if region.ndim == 2 else cv2.cvtColor(np.ascontiguousarray(region), cv2.COLOR_BGR2GRAY)
        if float(np.median(face)) < DARK_FACE:
            return "backlit" if float(scene.mean()) > BACKLIT_FRAME else "dark"
        return "bright" if float((face >= BURNT_LEVEL).mean()) >= BURNT_RATIO else ""
    if float(scene.mean()) < DARK_FRAME:
        return "dark"
    return "bright" if float((scene >= BURNT_LEVEL).mean()) >= BURNT_RATIO else ""


class LightingMonitor:
    """Chỉ đổi cảnh báo khi tình trạng mới lặp lại vài khung hình, để dòng chữ không nhấp nháy."""

    def __init__(self, frames: int = 3):
        self.frames = max(1, int(frames))
        self.reset()

    def reset(self) -> None:
        self.current = ""
        self._candidate = ""
        self._count = 0

    def update(self, issue: str) -> str:
        if issue == self.current:
            self._count = 0
            return self.current
        self._count = self._count + 1 if issue == self._candidate else 1
        self._candidate = issue
        if self._count >= self.frames:
            self.current = issue
            self._count = 0
        return self.current
