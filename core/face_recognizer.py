"""
Module trích xuất đặc trưng khuôn mặt sử dụng ArcFace (qua InsightFace).

Quy trình:
  1. Nhận ảnh khuôn mặt + landmarks từ SCRFD
  2. Căn chỉnh khuôn mặt (align) dựa trên 5 landmarks → ảnh 112x112
  3. Đưa vào ArcFace → vector 512 chiều
  4. Chuẩn hóa L2 → cosine similarity = dot product

Lý do cần căn chỉnh:
  ArcFace được train trên ảnh khuôn mặt đã căn chỉnh chuẩn (aligned).
  Nếu bỏ qua bước này, khuôn mặt nghiêng hoặc lệch sẽ cho embedding kém,
  dẫn đến similarity thấp dù đúng người.
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Optional
from loguru import logger

from core.config import config
from core.face_detector import DetectedFace


@dataclass
class FaceEmbedding:
    """Kết quả trích xuất embedding từ một khuôn mặt."""

    embedding: np.ndarray     # vector 512 chiều, đã normalize L2
    aligned_face: np.ndarray  # ảnh khuôn mặt đã căn chỉnh 112x112
    source_face: DetectedFace # khuôn mặt gốc từ detector

    @property
    def dimension(self) -> int:
        return len(self.embedding)


class FaceRecognizer:
    """
    Wrapper cho ArcFace model trong InsightFace.

    Khác với FaceDetector, class này load toàn bộ pipeline InsightFace
    (cả SCRFD lẫn ArcFace) vì InsightFace tích hợp bước align tự động
    khi gọi app.get(img) — align dùng landmarks từ SCRFD.

    Tuy nhiên, class này expose bước extract embedding riêng lẻ
    để có thể dùng với ảnh đã crop sẵn từ FaceDetector.
    """

    # Tọa độ chuẩn của 5 landmarks trên ảnh 112x112
    # InsightFace dùng template này để warp khuôn mặt về vị trí chuẩn
    ARCFACE_TEMPLATE = np.array([
        [38.2946, 51.6963],   # mắt trái
        [73.5318, 51.5014],   # mắt phải
        [56.0252, 71.7366],   # mũi
        [41.5493, 92.3655],   # miệng trái
        [70.7299, 92.2041],   # miệng phải
    ], dtype=np.float32)

    OUTPUT_SIZE = (112, 112)  # kích thước ảnh đầu vào ArcFace

    def __init__(self):
        self._app = None
        self._recognizer = None
        self._initialized = False

    def initialize(self) -> None:
        """
        Khởi tạo InsightFace với cả detection + recognition.
        ArcFace model (w600k_r50) ~170MB, tải tự động lần đầu.
        """
        if self._initialized:
            return

        try:
            from insightface.app import FaceAnalysis
            import onnxruntime as ort

            logger.info(
                f"Đang tải ArcFace model: {config.INSIGHTFACE_MODEL} "
                f"[provider={config.ACTIVE_PROVIDER}]"
            )

            _orig_session = ort.InferenceSession

            def _patched_session(model_path, **kwargs):
                kwargs["providers"] = config.PROVIDERS
                return _orig_session(model_path, **kwargs)

            ort.InferenceSession = _patched_session

            self._app = FaceAnalysis(
                name=config.INSIGHTFACE_MODEL,
                root=config.MODEL_DIR,
                allowed_modules=["detection", "recognition"],
            )
            self._app.prepare(
                ctx_id=config.CTX_ID,
                det_size=(config.DET_SIZE, config.DET_SIZE),
                det_thresh=config.DET_THRESH,
            )

            ort.InferenceSession = _orig_session

            self._recognizer = self._app.models.get("recognition")
            if self._recognizer is None:
                raise RuntimeError("Không tìm thấy recognition model trong InsightFace")

            self._initialized = True
            logger.success(
                f"FaceRecognizer sẵn sàng | "
                f"embedding_dim=512 | "
                f"provider={config.ACTIVE_PROVIDER}"
            )

        except Exception as e:
            logger.error(f"Không thể khởi tạo FaceRecognizer: {e}")
            raise

    def align_face(self, image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        """
        Căn chỉnh khuôn mặt về vị trí chuẩn 112x112 dựa trên landmarks.

        Dùng Affine Transform: tính ma trận biến đổi từ landmarks thực tế
        sang tọa độ chuẩn ARCFACE_TEMPLATE, sau đó warp ảnh.

        Args:
            image: Ảnh gốc BGR (toàn bộ frame, không phải crop).
            landmarks: 5 điểm mốc shape (5, 2) từ SCRFD.

        Returns:
            Ảnh khuôn mặt đã căn chỉnh, kích thước 112x112, BGR.
        """
        try:
            from skimage import transform as trans

            # [FIX] SimilarityTransform.from_estimate() chỉ có ở scikit-image mới
            # (>=0.26). Ở bản cũ hơn sẽ ném AttributeError (KHÔNG phải ImportError)
            # → bị except ở extract_embedding nuốt mất → MỌI embedding trả về None,
            # đăng ký/nhận diện hỏng hoàn toàn mà chỉ thấy log lỗi chung chung.
            # Giờ tự chọn API phù hợp với phiên bản đang cài.
            src = np.asarray(landmarks, dtype=np.float32)
            if hasattr(trans.SimilarityTransform, "from_estimate"):
                tform = trans.SimilarityTransform.from_estimate(src, self.ARCFACE_TEMPLATE)
            else:
                tform = trans.SimilarityTransform()
                tform.estimate(src, self.ARCFACE_TEMPLATE)
            M = tform.params[:2]  # ma trận 2x3

            aligned = cv2.warpAffine(
                image, M, self.OUTPUT_SIZE,
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT,
            )
            return aligned

        except ImportError:
            # Fallback nếu không có scikit-image: dùng estimateAffinePartial2D
            logger.warning("scikit-image không có, dùng OpenCV fallback để align")
            M, _ = cv2.estimateAffinePartial2D(
                landmarks.astype(np.float32),
                self.ARCFACE_TEMPLATE,
                method=cv2.LMEDS,
            )
            aligned = cv2.warpAffine(
                image, M, self.OUTPUT_SIZE,
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT,
            )
            return aligned

    def extract_embedding(
        self,
        image: np.ndarray,
        face: DetectedFace,
    ) -> Optional[FaceEmbedding]:
        """
        Trích xuất embedding từ một khuôn mặt đã phát hiện.

        Args:
            image: Ảnh gốc BGR (toàn bộ frame).
            face: DetectedFace từ FaceDetector (có landmarks).

        Returns:
            FaceEmbedding với vector 512 chiều đã normalize,
            hoặc None nếu có lỗi.
        """
        if not self._initialized:
            self.initialize()

        try:
            # Bước 1: Căn chỉnh khuôn mặt dùng landmarks từ SCRFD
            aligned = self.align_face(image, face.landmarks)

            # Bước 2: Đưa vào ArcFace — trả về vector shape (1, 512)
            embedding = self._recognizer.get_feat(aligned)

            # Flatten (1, 512) → (512,) — bắt buộc trước khi lưu Qdrant
            embedding = embedding.flatten()

            # Bước 3: Chuẩn hóa L2
            # Sau normalize: ||v|| = 1
            # → cosine_similarity(v1, v2) = dot(v1, v2)  (tính nhanh hơn)
            embedding = self._l2_normalize(embedding)

            return FaceEmbedding(
                embedding=embedding,
                aligned_face=aligned,
                source_face=face,
            )

        except Exception as e:
            logger.error(f"Lỗi khi trích xuất embedding: {e}")
            return None

    def extract_from_image(self, image: np.ndarray) -> List[FaceEmbedding]:
        """
        Chạy full pipeline: detect + align + extract embedding trên một ảnh.
        Dùng khi muốn xử lý ảnh tĩnh mà không cần FaceDetector riêng.

        Returns:
            Danh sách FaceEmbedding cho tất cả khuôn mặt trong ảnh.
        """
        if not self._initialized:
            self.initialize()

        try:
            # app.get() chạy cả SCRFD lẫn ArcFace trong một lần
            raw_faces = self._app.get(image)
            results = []

            for raw_face in raw_faces:
                if raw_face.embedding is None:
                    continue

                embedding = self._l2_normalize(raw_face.embedding.flatten())

                # Tạo DetectedFace từ kết quả raw
                from core.face_detector import DetectedFace
                bbox = raw_face.bbox.astype(int)
                h, w = image.shape[:2]
                x1, y1 = max(0, bbox[0]), max(0, bbox[1])
                x2, y2 = min(w, bbox[2]), min(h, bbox[3])

                detected = DetectedFace(
                    bbox=np.array([x1, y1, x2, y2]),
                    landmarks=raw_face.kps,
                    score=float(raw_face.det_score),
                    face_image=image[y1:y2, x1:x2].copy(),
                )

                aligned = self.align_face(image, raw_face.kps)

                results.append(FaceEmbedding(
                    embedding=embedding,
                    aligned_face=aligned,
                    source_face=detected,
                ))

            return results

        except Exception as e:
            logger.error(f"Lỗi khi xử lý ảnh: {e}")
            return []

    def compute_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray,
    ) -> float:
        """
        Tính cosine similarity giữa hai embedding đã normalize.

        Vì cả hai đã L2-normalize, cosine similarity = dot product.
        Kết quả nằm trong [-1, 1], giá trị càng cao càng giống nhau.
        Thực tế với khuôn mặt: cùng người ~0.5-1.0, khác người ~0.0-0.4.

        Args:
            embedding1, embedding2: vector 512 chiều đã normalize.

        Returns:
            float trong khoảng [-1, 1].
        """
        return float(np.dot(embedding1, embedding2))

    @staticmethod
    def _l2_normalize(embedding: np.ndarray) -> np.ndarray:
        """
        Chuẩn hóa vector về độ dài bằng 1 (unit vector).
        Đây là bước bắt buộc trước khi lưu vào Qdrant và so sánh.
        """
        norm = np.linalg.norm(embedding)
        if norm == 0:
            return embedding
        return (embedding / norm).astype(np.float32)

    def __repr__(self) -> str:
        status = "ready" if self._initialized else "not initialized"
        return f"FaceRecognizer(model=ArcFace, dim=512, status={status})"
