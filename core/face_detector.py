"""
Module phát hiện khuôn mặt sử dụng SCRFD (qua InsightFace).

SCRFD trả về:
  - bounding box [x1, y1, x2, y2]
  - 5 facial landmarks (mắt trái, mắt phải, mũi, miệng trái, miệng phải)
  - detection score (confidence)

Landmarks này sẽ được dùng để căn chỉnh khuôn mặt trước khi đưa vào ArcFace.
"""

import threading
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from loguru import logger

from core.config import config

_ORT_INIT_LOCK = threading.Lock()
# Chỉ một luồng chạy model tại một thời điểm (session DirectML không an toàn khi gọi song song).
# Khóa giữ theo từng lần suy luận, nên kiosk vẫn chạy xen kẽ khi Admin đang đăng ký nhiều ảnh.
INFERENCE_LOCK = threading.RLock()


class FaceDetectionError(RuntimeError):
    """Model phát hiện khuôn mặt bị lỗi (khác với việc ảnh không có khuôn mặt)."""


@dataclass
class DetectedFace:
    """Kết quả phát hiện một khuôn mặt trong ảnh."""

    bbox: np.ndarray          # [x1, y1, x2, y2] — tọa độ pixel
    landmarks: np.ndarray     # shape (5, 2) — 5 điểm mốc (x, y)
    score: float              # confidence score từ SCRFD (0.0 - 1.0)
    face_image: Optional[np.ndarray] = field(default=None)  # vùng ảnh đã crop

    @property
    def width(self) -> int:
        return int(self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> int:
        return int(self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> Tuple[int, int]:
        cx = int((self.bbox[0] + self.bbox[2]) / 2)
        cy = int((self.bbox[1] + self.bbox[3]) / 2)
        return cx, cy


# Khuôn mặt thứ hai nhỏ hơn tỷ lệ này (theo diện tích) được coi là người đứng xa phía sau
BACKGROUND_FACE_RATIO = 0.3


def pick_main_face(faces: List[DetectedFace]) -> Optional[DetectedFace]:
    """
    Khuôn mặt chính của ảnh đăng ký, hoặc None nếu không có ai hoặc có người khác đứng gần như ngang hàng.
    Bước chụp và bước đăng ký dùng chung hàm này để ảnh đã chụp được thì không bị từ chối về sau.
    """
    if not faces:
        return None
    ranked = sorted(faces, key=lambda f: f.area, reverse=True)
    if len(ranked) > 1 and ranked[1].area > BACKGROUND_FACE_RATIO * ranked[0].area:
        return None
    return ranked[0]


class FaceDetector:
    """
    Wrapper cho SCRFD detector trong InsightFace.

    InsightFace tích hợp SCRFD sẵn trong FaceAnalysis.
    Khi gọi app.get(img), nó chạy:
      1. SCRFD  → phát hiện bbox + landmarks
      2. ArcFace → trích xuất embedding

    Class này chỉ dùng bước 1 (detection), tách riêng để dễ kiểm soát.
    """

    def __init__(self):
        self._app = None
        self._initialized = False

    def initialize(self) -> None:
        """
        Khởi tạo InsightFace FaceAnalysis với provider tốt nhất có sẵn.
        Provider được tự động resolve: DirectML (AMD) > CUDA (NVIDIA) > CPU.
        Truyền `providers` trực tiếp qua API chính thức của FaceAnalysis
        và đồng bộ hóa bằng `_ORT_INIT_LOCK` (không monkey-patch toàn cục).
        """
        if self._initialized:
            return

        with _ORT_INIT_LOCK:
            if self._initialized:
                return

            try:
                from insightface.app import FaceAnalysis

                logger.info(
                    f"Đang tải model: {config.INSIGHTFACE_MODEL} "
                    f"[provider={config.ACTIVE_PROVIDER}]"
                )

                self._app = FaceAnalysis(
                    name=config.INSIGHTFACE_MODEL,
                    root=config.MODEL_DIR,
                    allowed_modules=["detection"],
                    providers=config.PROVIDERS,
                )
                self._app.prepare(
                    ctx_id=config.CTX_ID,
                    det_size=(config.DET_SIZE, config.DET_SIZE),
                    det_thresh=config.DET_THRESH,
                )

                self._initialized = True
                logger.success(
                    f"FaceDetector sẵn sàng | "
                    f"model={config.INSIGHTFACE_MODEL} | "
                    f"det_size={config.DET_SIZE} | "
                    f"provider={config.ACTIVE_PROVIDER}"
                )

            except Exception as e:
                logger.error(f"Không thể khởi tạo FaceDetector: {e}")
                raise

    def detect(
        self,
        image: np.ndarray,
        min_face_size: int = 30,
        raise_on_error: bool = False,
    ) -> List[DetectedFace]:
        """
        Phát hiện tất cả khuôn mặt trong ảnh.

        Args:
            image: Ảnh BGR (đọc bằng OpenCV) hoặc RGB.
            min_face_size: Bỏ qua khuôn mặt nhỏ hơn min_face_size pixel.
            raise_on_error: Ném FaceDetectionError khi model lỗi thay vì trả về danh sách rỗng.

        Returns:
            Danh sách DetectedFace, sắp xếp theo diện tích giảm dần
            (khuôn mặt lớn nhất — gần camera nhất — đứng đầu).
        """
        if not self._initialized:
            self.initialize()

        if image is None or image.size == 0:
            logger.warning("Ảnh đầu vào rỗng hoặc None")
            return []

        try:
            # InsightFace nhận ảnh BGR (chuẩn OpenCV)
            with INFERENCE_LOCK:
                raw_faces = self._app.get(image)

            results: List[DetectedFace] = []

            for face in raw_faces:
                bbox = face.bbox.astype(int)         # [x1, y1, x2, y2]
                landmarks = face.kps                 # shape (5, 2)
                score = float(face.det_score)

                # Clamp bbox trong giới hạn ảnh
                h, w = image.shape[:2]
                x1 = max(0, bbox[0])
                y1 = max(0, bbox[1])
                x2 = min(w, bbox[2])
                y2 = min(h, bbox[3])

                face_w = x2 - x1
                face_h = y2 - y1

                # Bỏ qua khuôn mặt quá nhỏ
                if face_w < min_face_size or face_h < min_face_size:
                    continue

                # Crop vùng khuôn mặt từ ảnh gốc
                face_image = image[y1:y2, x1:x2].copy()

                detected = DetectedFace(
                    bbox=np.array([x1, y1, x2, y2]),
                    landmarks=landmarks,
                    score=score,
                    face_image=face_image,
                )
                results.append(detected)

            # Sắp xếp: khuôn mặt lớn nhất trước
            results.sort(key=lambda f: f.area, reverse=True)

            logger.debug(f"Phát hiện {len(results)} khuôn mặt")
            return results

        except Exception as e:
            logger.error(f"Lỗi khi phát hiện khuôn mặt: {e}")
            if raise_on_error:
                raise FaceDetectionError(f"Model phát hiện khuôn mặt bị lỗi: {e}") from e
            return []

    def detect_largest(self, image: np.ndarray) -> Optional[DetectedFace]:
        """
        Chỉ trả về khuôn mặt lớn nhất trong ảnh.
        Dùng khi đăng ký nhân viên (1 người trước camera).
        """
        faces = self.detect(image)
        return faces[0] if faces else None

    def draw_detections(
        self,
        image: np.ndarray,
        faces: List[DetectedFace],
        draw_landmarks: bool = True,
        draw_score: bool = True,
    ) -> np.ndarray:
        """
        Vẽ bounding box và landmarks lên ảnh để debug/hiển thị.

        Args:
            image: Ảnh gốc (không bị thay đổi, trả về bản copy).
            faces: Danh sách khuôn mặt đã phát hiện.
            draw_landmarks: Có vẽ 5 điểm mốc không.
            draw_score: Có hiển thị confidence score không.

        Returns:
            Ảnh đã vẽ annotation.
        """
        output = image.copy()

        # Màu sắc
        COLOR_BOX = (0, 255, 0)        # xanh lá — bounding box
        COLOR_LANDMARK = (0, 0, 255)   # đỏ — landmarks
        COLOR_TEXT = (255, 255, 255)   # trắng — text

        for i, face in enumerate(faces):
            x1, y1, x2, y2 = face.bbox

            # Vẽ bounding box
            cv2.rectangle(output, (x1, y1), (x2, y2), COLOR_BOX, 2)

            # Hiển thị confidence score
            if draw_score:
                label = f"Face {i+1}: {face.score:.2f}"
                cv2.putText(
                    output, label,
                    (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    COLOR_TEXT, 1, cv2.LINE_AA,
                )

            # Vẽ 5 landmarks
            if draw_landmarks and face.landmarks is not None:
                landmark_names = ["Mắt T", "Mắt P", "Mũi", "Miệng T", "Miệng P"]
                for j, (lx, ly) in enumerate(face.landmarks.astype(int)):
                    cv2.circle(output, (lx, ly), 3, COLOR_LANDMARK, -1)

        return output

    @staticmethod
    def preprocess_image(image_path: str) -> Optional[np.ndarray]:
        """
        Đọc ảnh từ file, trả về numpy array BGR.
        """
        try:
            # cv2.imread không đọc được đường dẫn có dấu tiếng Việt trên Windows
            raw = np.fromfile(image_path, dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
        except OSError:
            img = None
        if img is None:
            logger.error(f"Không đọc được ảnh: {image_path}")
            return None
        return img

    def __repr__(self) -> str:
        status = "ready" if self._initialized else "not initialized"
        return f"FaceDetector(model={config.INSIGHTFACE_MODEL}, status={status})"
