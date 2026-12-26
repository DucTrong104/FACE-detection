"""
Kiểm tra chất lượng mẫu khi đăng ký khuôn mặt (không phụ thuộc InsightFace/Qdrant):
  - độ nét của ảnh khuôn mặt đã căn chỉnh 112x112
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
