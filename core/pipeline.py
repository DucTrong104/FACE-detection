"""
Module pipeline tổng hợp — kết nối SCRFD + ArcFace + Qdrant.

Đây là điểm vào duy nhất cho toàn bộ luồng nhận diện.
Các module bên ngoài (API, camera, script) chỉ cần dùng class này,
không cần biết chi tiết từng bước bên trong.

Luồng xử lý một frame:
  1. FaceDetector (SCRFD)    → phát hiện bbox + landmarks
  2. FaceRecognizer (ArcFace) → căn chỉnh + trích xuất embedding 512 chiều
  3. VectorStore (Qdrant)     → tìm kiếm nearest neighbor
  4. Pipeline                 → tổng hợp kết quả, trả về RecognitionResult
"""

from datetime import datetime, timezone, timedelta
import shutil
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import cv2
from loguru import logger

from core.config import config
from core.antispoof import AntiSpoofDetector
from core.device_spoof_detector import DeviceSpoofDetector
from core.face_detector import FaceDetector, DetectedFace, FaceDetectionError, pick_main_face
from core.face_quality import count_identity_groups, face_sharpness, lighting_issue
from core.face_recognizer import FaceRecognizer, FaceEmbedding
from core.liveness import LivenessChallenge
from core.low_light import (
    FrameLightingMetrics,
    LightingCondition,
    assess_face_lighting,
    enhance_low_light_frame,
    estimate_ambient_luma,
)
from core.mask_augment import add_synthetic_mask
from core.vector_store import (
    VectorStore,
    SearchResult,
    VectorStoreUnavailableError,
    VectorStoreMetadataError,
    GenerationInconsistencyError,
    LIFECYCLE_STAGING_NEW,
    LIFECYCLE_GENERATION_READY,
    LIFECYCLE_DELETING,
    LIFECYCLE_LOCKED,
    LIFECYCLE_MIGRATION_FAILED,
    LIFECYCLE_UNCERTAIN,
    acquire_registration_lock,
)
from core.validation import (
    normalize_employee_id,
    validate_employee_id,
    validate_full_name,
    validate_sample_count,
)


def delete_employee_images(employee_id: str, data_dir: Optional[str] = None) -> bool:
    """
    Xóa thư mục ảnh sinh trắc học thô `data/employees/<employee_id>` một cách an toàn.
    Kiểm tra chặt chẽ định dạng mã nhân viên và phạm vi thư mục cha để ngăn path traversal.
    Trả về True nếu đã xóa thư mục tồn tại, False nếu không có thư mục ảnh nào.
    """
    ok, err = validate_employee_id(employee_id)
    if not ok:
        raise ValueError(err)

    norm_id = normalize_employee_id(employee_id)
    employees_root = (Path(data_dir or config.DATA_DIR) / "employees").resolve()
    if not employees_root.exists() or not employees_root.is_dir():
        return False

    removed = False
    for entry in list(employees_root.iterdir()):
        if not entry.is_dir() or entry.is_symlink():
            continue
        resolved = entry.resolve()
        if resolved.parent != employees_root or resolved == employees_root:
            continue
        if normalize_employee_id(entry.name) == norm_id:
            shutil.rmtree(resolved)
            logger.info(f"Đã xóa thư mục ảnh thô của nhân viên {norm_id}: {resolved}")
            removed = True
    return removed


# ------------------------------------------------------------------
# Enum và Dataclass kết quả
# ------------------------------------------------------------------

class RecognitionStatus(Enum):
    """Trạng thái nhận diện của một khuôn mặt."""
    RECOGNIZED              = "recognized"               # nhận diện thành công
    UNKNOWN                 = "unknown"                  # không tìm thấy trong database
    LOW_QUALITY             = "low_quality"              # ảnh khuôn mặt quá tối/mờ/nhỏ
    AMBIGUOUS               = "ambiguous"                # có nhiều ứng viên, không đủ chắc chắn
    QDRANT_UNAVAILABLE      = "qdrant_unavailable"       # lỗi kết nối/truy vấn Qdrant
    METADATA_UNAVAILABLE    = "metadata_unavailable"     # lỗi đọc metadata thế hệ
    GENERATION_INCONSISTENT = "generation_inconsistent"  # xung đột/lệch snapshot thế hệ
    ERROR                   = "error"                    # lỗi kỹ thuật


class RegistrationStatus(str, Enum):
    """Trạng thái kết quả có cấu trúc cho nghiệp vụ đăng ký / thay thế nhân viên."""

    FAILED_NOT_ACTIVATED = "failed_not_activated"
    ACTIVATED_GC_INCOMPLETE = "activated_gc_incomplete"
    ACTIVATED = "activated"
    INDETERMINATE = "indeterminate"


@dataclass
class RegistrationOutcome:
    """Kết quả có cấu trúc khi đăng ký hoặc thay thế nhân viên."""

    status: RegistrationStatus
    ok: bool
    message: str
    employee_id: str = ""
    active_generation: Optional[str] = None
    retired_generations: List[str] = field(default_factory=list)
    error: Optional[str] = None
    warning: Optional[str] = None

    @property
    def is_activated(self) -> bool:
        return self.status in (
            RegistrationStatus.ACTIVATED,
            RegistrationStatus.ACTIVATED_GC_INCOMPLETE,
        )


@dataclass
class RecognitionResult:
    """Kết quả nhận diện cho một khuôn mặt trong frame."""

    status: RecognitionStatus
    detected_face: DetectedFace          # thông tin từ SCRFD
    embedding: Optional[np.ndarray]      # vector 512 chiều (None nếu lỗi)
    match: Optional[SearchResult]        # kết quả khớp từ Qdrant (None nếu Unknown)
    processing_time_ms: float            # thời gian xử lý (ms)
    aligned_face: Optional[np.ndarray] = field(default=None)  # ảnh 112x112
    error_message: Optional[str] = field(default=None)        # chi tiết lỗi hạ tầng nếu có
    real_score: Optional[float] = field(default=None)         # xác suất người thật (None nếu không đo)
    lighting_condition: LightingCondition = field(default=LightingCondition.NORMAL)
    roi_luma: Optional[float] = field(default=None)
    blur_score: Optional[float] = field(default=None)
    spoof_device_label: Optional[str] = field(default=None)   # nhãn thiết bị giả mạo nếu chồng lấn mặt

    # --- Shortcut properties ---

    @property
    def employee_id(self) -> Optional[str]:
        return self.match.employee_id if self.match else None

    @property
    def full_name(self) -> Optional[str]:
        return self.match.full_name if self.match else None

    @property
    def similarity(self) -> float:
        return self.match.similarity if self.match else 0.0

    @property
    def is_recognized(self) -> bool:
        return self.status == RecognitionStatus.RECOGNIZED

    @property
    def display_label(self) -> str:
        """Nhãn hiển thị lên màn hình camera."""
        if self.status == RecognitionStatus.RECOGNIZED:
            return f"{self.full_name} ({self.similarity:.2f})"
        elif self.status == RecognitionStatus.UNKNOWN:
            return "Unknown"
        elif self.status == RecognitionStatus.LOW_QUALITY:
            return "Low Quality"
        elif self.status == RecognitionStatus.AMBIGUOUS:
            return "Ambiguous"
        elif self.status == RecognitionStatus.QDRANT_UNAVAILABLE:
            return "Qdrant Unavailable"
        elif self.status == RecognitionStatus.METADATA_UNAVAILABLE:
            return "Metadata Unavailable"
        elif self.status == RecognitionStatus.GENERATION_INCONSISTENT:
            return "Generation Inconsistent"
        return "Error"

    @property
    def label_color(self) -> Tuple[int, int, int]:
        """Màu BGR để vẽ lên frame."""
        colors = {
            RecognitionStatus.RECOGNIZED:              (0, 255, 0),    # xanh lá
            RecognitionStatus.UNKNOWN:                 (0, 0, 255),    # đỏ
            RecognitionStatus.LOW_QUALITY:             (0, 165, 255),  # cam
            RecognitionStatus.AMBIGUOUS:               (0, 255, 255),  # vàng
            RecognitionStatus.QDRANT_UNAVAILABLE:      (0, 140, 255),  # cam đậm
            RecognitionStatus.METADATA_UNAVAILABLE:    (0, 140, 255),  # cam đậm
            RecognitionStatus.GENERATION_INCONSISTENT: (0, 140, 255),  # cam đậm
            RecognitionStatus.ERROR:                   (128, 128, 128) # xám
        }
        return colors.get(self.status, (128, 128, 128))


@dataclass
class FrameResult:
    """Kết quả xử lý toàn bộ một frame từ camera."""

    results: List[RecognitionResult]    # danh sách kết quả, mỗi khuôn mặt một item
    frame_time_ms: float                # tổng thời gian xử lý frame
    face_count: int                     # số khuôn mặt phát hiện được
    lighting_condition: LightingCondition = field(default=LightingCondition.NORMAL)
    ambient_luma: Optional[float] = field(default=None)
    roi_luma: Optional[float] = field(default=None)
    blur_score: Optional[float] = field(default=None)
    low_light_enhanced: bool = field(default=False)
    lighting: str = ""                  # "dark", "bright", "backlit" hoặc "" nếu ánh sáng ổn

    @property
    def recognized_count(self) -> int:
        return sum(1 for r in self.results if r.is_recognized)

    @property
    def recognized_employees(self) -> List[str]:
        return [r.employee_id for r in self.results if r.is_recognized]


# ------------------------------------------------------------------
# Pipeline chính
# ------------------------------------------------------------------

class FaceRecognitionPipeline:
    """
    Pipeline tổng hợp SCRFD + ArcFace + Qdrant.

    Sử dụng:
        pipeline = FaceRecognitionPipeline()
        pipeline.initialize()

        # Nhận diện từ ảnh file
        results = pipeline.process_image("photo.jpg")

        # Nhận diện từ frame camera
        frame_result = pipeline.process_frame(frame)

        # Đăng ký nhân viên mới
        pipeline.register_employee("EMP001", "Nguyen Van A", images)
    """

    # Ngưỡng chất lượng khuôn mặt tối thiểu (dùng chung cho nhận diện và đăng ký)
    MIN_FACE_SCORE = config.ENROLL_MIN_FACE_SCORE
    MIN_FACE_SIZE  = 60       # pixel, bỏ qua khuôn mặt quá nhỏ

    def __init__(self):
        self.detector     = FaceDetector()
        self.recognizer   = FaceRecognizer()
        self.store        = VectorStore()
        self.antispoof    = AntiSpoofDetector()
        self.device_spoof = DeviceSpoofDetector()
        self._initialized = False
        self._last_light_log_state: Optional[LightingCondition] = None
        self._last_light_log_ts: float = 0.0

    def initialize(self) -> None:
        """
        Khởi tạo tất cả các module.
        Gọi một lần trước khi dùng pipeline.
        """
        if self._initialized:
            return

        logger.info("Khởi tạo pipeline nhận diện khuôn mặt...")
        t0 = time.time()

        self.detector.initialize()
        self.recognizer.initialize()
        self.antispoof.initialize()
        self.device_spoof.initialize()
        self.store.initialize()

        elapsed = (time.time() - t0) * 1000
        self._initialized = True

        logger.success(
            f"Pipeline sẵn sàng | "
            f"model={config.INSIGHTFACE_MODEL} | "
            f"threshold={config.SIMILARITY_THRESHOLD} | "
            f"khởi tạo trong {elapsed:.0f}ms"
        )

    # ------------------------------------------------------------------
    # XỬ LÝ NHẬN DIỆN
    # ------------------------------------------------------------------

    def _log_lighting_transition(self, metrics: FrameLightingMetrics) -> None:
        """Ghi log chẩn đoán ánh sáng theo sự kiện đổi trạng thái hoặc giới hạn tần suất (10s)."""
        now = time.monotonic()
        last_state = getattr(self, "_last_light_log_state", None)
        last_ts = getattr(self, "_last_light_log_ts", 0.0)
        if metrics.condition == last_state and (now - last_ts) < 10.0:
            return
        if metrics.condition == LightingCondition.NORMAL and last_state in (None, LightingCondition.NORMAL):
            return
        self._last_light_log_state = metrics.condition
        self._last_light_log_ts = now
        logger.info(
            f"Lighting | state={metrics.condition.value} | "
            f"ambient_Y={metrics.ambient_luma:.1f} | "
            f"roi_Y={'n/a' if metrics.roi_luma is None else f'{metrics.roi_luma:.1f}'} | "
            f"blur={'n/a' if metrics.roi_sharpness is None else f'{metrics.roi_sharpness:.1f}'} | "
            f"enhanced={metrics.enhanced}"
        )

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        """
        Xử lý một frame từ camera: detect → embed → search.

        Trong môi trường thiếu sáng:
          - Tăng cường luma thích ứng nhẹ chỉ cho bước phát hiện khuôn mặt (SCRFD) và chống giả mạo
            thụ động (MiniFASNet) khi độ sáng rơi dưới ngưỡng cấu hình.
          - Giữ nguyên khung hình gốc cho ArcFace để bảo toàn độ chính xác nhận diện và biên an toàn.

        Args:
            frame: Ảnh BGR từ OpenCV (cv2.VideoCapture.read()).

        Returns:
            FrameResult chứa danh sách RecognitionResult cho mỗi khuôn mặt.
        """
        if not self._initialized:
            self.initialize()

        t_frame_start = time.time()

        ambient_luma, ambient_glare = estimate_ambient_luma(frame)
        detect_frame = frame
        was_enhanced = False
        enhanced_luma: Optional[float] = None
        if config.LOW_LIGHT_ENHANCE_ENABLED and ambient_luma < config.LOW_LIGHT_LUMA_THRESHOLD:
            detect_frame, was_enhanced, enhanced_luma = enhance_low_light_frame(
                frame,
                luma=ambient_luma,
                low_light_threshold=config.LOW_LIGHT_LUMA_THRESHOLD,
                too_dark_threshold=config.TOO_DARK_LUMA_THRESHOLD,
                target_luma=config.LOW_LIGHT_TARGET_LUMA,
                clahe_clip=config.LOW_LIGHT_CLAHE_CLIP,
            )

        # Bước 1: Phát hiện khuôn mặt bằng SCRFD (dùng ảnh tăng cường luma khi thiếu sáng)
        faces = self.detector.detect(detect_frame, min_face_size=self.MIN_FACE_SIZE, raise_on_error=True)

        results = []
        primary_metrics: Optional[FrameLightingMetrics] = None
        for idx, face in enumerate(faces):
            try:
                metrics = assess_face_lighting(
                    frame,
                    face.bbox,
                    ambient_luma=ambient_luma,
                    ambient_glare=ambient_glare,
                    low_light_threshold=config.LOW_LIGHT_LUMA_THRESHOLD,
                    too_dark_threshold=config.TOO_DARK_LUMA_THRESHOLD,
                    enhanced=was_enhanced,
                    enhanced_luma=enhanced_luma,
                )
                if idx == 0:
                    primary_metrics = metrics
                result = self._process_single_face(
                    frame,
                    face,
                    lighting=metrics,
                    enhanced_frame=detect_frame if was_enhanced else None,
                )
            except Exception as exc:
                logger.error(f"Lỗi xử lý khuôn mặt đơn lẻ: {exc}")
                result = RecognitionResult(
                    status=RecognitionStatus.ERROR,
                    detected_face=face,
                    embedding=None,
                    match=None,
                    processing_time_ms=0.0,
                )
            results.append(result)

        if primary_metrics is None:
            primary_metrics = assess_face_lighting(
                frame,
                None,
                ambient_luma=ambient_luma,
                ambient_glare=ambient_glare,
                low_light_threshold=config.LOW_LIGHT_LUMA_THRESHOLD,
                too_dark_threshold=config.TOO_DARK_LUMA_THRESHOLD,
                enhanced=was_enhanced,
                enhanced_luma=enhanced_luma,
            )
        self._log_lighting_transition(primary_metrics)

        # Bước 5 (chạy tối đa 1 lần/frame khi có người được nhận diện): phát hiện điện thoại/TV/laptop/sách chồng lấn mặt
        device_spoof = getattr(self, "device_spoof", None)
        recognized_results = [r for r in results if r.status == RecognitionStatus.RECOGNIZED]
        if recognized_results and device_spoof is not None and device_spoof.available:
            devices = device_spoof.detect_devices(frame)
            if devices:
                logger.debug(
                    "Thiết bị phát hiện: "
                    + ", ".join(f"{d.label}({d.confidence:.2f})" for d in devices)
                )
                for r in recognized_results:
                    hit = device_spoof.check_face_overlap(r.detected_face.bbox, devices)
                    if hit is not None:
                        dev, ioa = hit
                        r.real_score = 0.0
                        r.spoof_device_label = dev.label
                        logger.warning(
                            f"Phát hiện thiết bị giả mạo '{dev.label}' (conf={dev.confidence:.2f}, "
                            f"IoA={ioa:.2f}) chồng lấn khuôn mặt {r.employee_id} → chặn ngay."
                        )

        frame_time = (time.time() - t_frame_start) * 1000

        return FrameResult(
            results=results,
            frame_time_ms=frame_time,
            face_count=len(faces),
            lighting_condition=primary_metrics.condition,
            ambient_luma=primary_metrics.ambient_luma,
            roi_luma=primary_metrics.roi_luma,
            blur_score=primary_metrics.roi_sharpness,
            low_light_enhanced=was_enhanced,
            lighting=self._lighting(frame, faces),
        )

    def _lighting(self, frame: np.ndarray, faces: List[DetectedFace]) -> str:
        """Chỉ để nhắc người dùng, nên lỗi ở đây không được làm hỏng việc nhận diện."""
        try:
            aligned = self.recognizer.align_face(frame, faces[0].landmarks) if faces else None
            return lighting_issue(frame, aligned)
        except Exception as exc:
            logger.debug(f"Không đo được ánh sáng: {exc}")
            return ""

    # Mặt lệch quá mức này thì không vẽ khẩu trang; mỗi lần đăng ký thêm tối đa hai mẫu
    MASK_MAX_YAW = 0.12
    MASK_MAX_SAMPLES = 2

    def _masked_embedding(self, image: np.ndarray, face: DetectedFace) -> Optional[np.ndarray]:
        """Mẫu đeo khẩu trang của ảnh nhìn thẳng, hoặc None nếu ảnh không phù hợp."""
        yaw = LivenessChallenge._compute_yaw_ratio(face.landmarks)
        if yaw is None or abs(yaw) > self.MASK_MAX_YAW:
            return None
        masked = add_synthetic_mask(image, face.landmarks)
        if masked is None:
            return None
        result = self.recognizer.extract_embedding(masked, face)
        return None if result is None else result.embedding

    def _process_single_face(
        self,
        frame: np.ndarray,
        face: DetectedFace,
        lighting: Optional[FrameLightingMetrics] = None,
        enhanced_frame: Optional[np.ndarray] = None,
    ) -> RecognitionResult:
        """Xử lý nhận diện cho một khuôn mặt đã phát hiện."""

        t_start = time.time()
        light_cond = lighting.condition if lighting is not None else LightingCondition.NORMAL
        roi_luma = lighting.roi_luma if lighting is not None else None
        blur_score = lighting.roi_sharpness if lighting is not None else None

        # Kiểm tra chất lượng: bỏ qua khuôn mặt detection score thấp
        if face.score < self.MIN_FACE_SCORE:
            return RecognitionResult(
                status=RecognitionStatus.LOW_QUALITY,
                detected_face=face,
                embedding=None,
                match=None,
                processing_time_ms=(time.time() - t_start) * 1000,
                lighting_condition=light_cond,
                roi_luma=roi_luma,
                blur_score=blur_score,
            )

        # Bước 2: Trích xuất embedding bằng ArcFace (luôn chạy trên ảnh gốc chưa CLAHE)
        face_embedding: Optional[FaceEmbedding] = \
            self.recognizer.extract_embedding(frame, face)

        if face_embedding is None:
            return RecognitionResult(
                status=RecognitionStatus.ERROR,
                detected_face=face,
                embedding=None,
                match=None,
                processing_time_ms=(time.time() - t_start) * 1000,
                lighting_condition=light_cond,
                roi_luma=roi_luma,
                blur_score=blur_score,
            )

        # Bước 3: Tìm kiếm trong Qdrant (trả về cả kết quả lẫn trạng thái trong một truy vấn)
        try:
            match, status_str = self.store.match_with_status(face_embedding.embedding)
        except VectorStoreMetadataError as exc:
            logger.error(f"Metadata thế hệ không khả dụng khi nhận diện: {exc}")
            return RecognitionResult(
                status=RecognitionStatus.METADATA_UNAVAILABLE,
                detected_face=face,
                embedding=face_embedding.embedding,
                match=None,
                processing_time_ms=(time.time() - t_start) * 1000,
                aligned_face=face_embedding.aligned_face,
                error_message=str(exc),
                lighting_condition=light_cond,
                roi_luma=roi_luma,
                blur_score=blur_score,
            )
        except GenerationInconsistencyError as exc:
            logger.error(f"Không nhất quán snapshot thế hệ khi nhận diện: {exc}")
            return RecognitionResult(
                status=RecognitionStatus.GENERATION_INCONSISTENT,
                detected_face=face,
                embedding=face_embedding.embedding,
                match=None,
                processing_time_ms=(time.time() - t_start) * 1000,
                aligned_face=face_embedding.aligned_face,
                error_message=str(exc),
                lighting_condition=light_cond,
                roi_luma=roi_luma,
                blur_score=blur_score,
            )
        except VectorStoreUnavailableError as exc:
            logger.error(f"Qdrant không khả dụng khi nhận diện: {exc}")
            return RecognitionResult(
                status=RecognitionStatus.QDRANT_UNAVAILABLE,
                detected_face=face,
                embedding=face_embedding.embedding,
                match=None,
                processing_time_ms=(time.time() - t_start) * 1000,
                aligned_face=face_embedding.aligned_face,
                error_message=str(exc),
                lighting_condition=light_cond,
                roi_luma=roi_luma,
                blur_score=blur_score,
            )

        status = {
            "recognized": RecognitionStatus.RECOGNIZED,
            "ambiguous": RecognitionStatus.AMBIGUOUS,
        }.get(status_str, RecognitionStatus.UNKNOWN)

        # Bước 4: chỉ đo người thật/giả cho khuôn mặt đã nhận ra (người lạ không chấm công được).
        # Khi phòng thiếu sáng (không phải tối đen), đưa khung hình đã tăng cường luma nhẹ vào MiniFASNet
        # để tránh vùng tối bị hiểu nhầm thành viền màn hình / ảnh phát lại.
        real_score: Optional[float] = None
        antispoof = getattr(self, "antispoof", None)
        if status == RecognitionStatus.RECOGNIZED and antispoof is not None:
            antispoof_input = frame
            if (
                config.LOW_LIGHT_ENHANCE_ENABLED
                and light_cond in (LightingCondition.LOW_LIGHT, LightingCondition.BLURRY)
            ):
                if enhanced_frame is not None:
                    antispoof_input = enhanced_frame
                else:
                    antispoof_input, _, _ = enhance_low_light_frame(
                        frame,
                        luma=roi_luma,
                        low_light_threshold=config.LOW_LIGHT_LUMA_THRESHOLD,
                        too_dark_threshold=config.TOO_DARK_LUMA_THRESHOLD,
                        target_luma=config.LOW_LIGHT_TARGET_LUMA,
                        clahe_clip=config.LOW_LIGHT_CLAHE_CLIP,
                    )
            elif (
                config.LOW_LIGHT_ENHANCE_ENABLED
                and enhanced_frame is not None
                and light_cond == LightingCondition.NORMAL
                and lighting is not None
                and lighting.ambient_luma < config.LOW_LIGHT_LUMA_THRESHOLD
            ):
                # Trường hợp mặt sáng nhờ màn hình nhưng nền phòng tối đen: dùng khung hình đã nâng nền nhẹ
                antispoof_input = enhanced_frame
            real_score = antispoof.real_score(antispoof_input, face.bbox)

        processing_time = (time.time() - t_start) * 1000

        sim_str = f"{match.similarity:.3f}" if match else "0.000"
        logger.debug(
            f"Face | status={status.value} | "
            f"{'→ ' + match.employee_id if match else 'Unknown'} | "
            f"sim={sim_str} | "
            f"real={'n/a' if real_score is None else f'{real_score:.2f}'} | "
            f"light={light_cond.value} | "
            f"{processing_time:.1f}ms"
        )

        return RecognitionResult(
            status=status,
            detected_face=face,
            embedding=face_embedding.embedding,
            match=match,
            processing_time_ms=processing_time,
            aligned_face=face_embedding.aligned_face,
            real_score=real_score,
            lighting_condition=light_cond,
            roi_luma=roi_luma,
            blur_score=blur_score,
        )

    def process_image(self, image_path: str) -> List[RecognitionResult]:
        """
        Nhận diện từ file ảnh tĩnh.

        Returns:
            Danh sách kết quả nhận diện cho từng khuôn mặt trong ảnh.
        """
        frame = FaceDetector.preprocess_image(image_path)
        if frame is None:
            return []

        result = self.process_frame(frame)
        return result.results

    # ------------------------------------------------------------------
    # ĐĂNG KÝ NHÂN VIÊN
    # ------------------------------------------------------------------

    def _employee_exists_safe(self, employee_id: str) -> bool:
        """Kiểm tra trùng mã nhân viên bao gồm cả các bản ghi legacy chưa chuẩn hóa hoa/thường."""
        try:
            return self.store.employee_exists(employee_id, include_unnormalized=True)
        except TypeError:
            return self.store.employee_exists(employee_id)

    def register_employee(
        self,
        employee_id: str,
        full_name: str,
        images: List[np.ndarray],
        min_samples: int = 1,
        embeddings: Optional[List[np.ndarray]] = None,
        allow_existing: bool = False,
        replace_existing: bool = False,
    ) -> Tuple[bool, str]:
        """
        Đăng ký nhân viên vào hệ thống với cơ chế kiểm tra trùng lặp nguyên tử (atomic).

        Args:
            employee_id: Mã nhân viên duy nhất, ví dụ "EMP001".
            full_name: Tên đầy đủ.
            images: Danh sách ảnh BGR (tối thiểu 1, khuyến nghị 3–5).
            min_samples: Số mẫu hợp lệ tối thiểu để đăng ký thành công (>= 1).
            embeddings: Danh sách embedding đã trích xuất sẵn (nếu có).
            allow_existing: Cho phép nối thêm mẫu mới vào nhân viên đã tồn tại.
            replace_existing: Thay thế toàn bộ mẫu cũ chỉ sau khi mẫu mới đã lưu thành công.

        Returns:
            (success: bool, message: str)
        """
        self._last_registration_outcome = None
        if not self._initialized:
            self.initialize()

        if allow_existing and replace_existing:
            return False, "Không thể bật đồng thời allow_existing và replace_existing."

        ok, err = validate_employee_id(employee_id)
        if not ok:
            return False, err
        employee_id = normalize_employee_id(employee_id)

        full_name = (full_name or "").strip()
        ok, err = validate_full_name(full_name)
        if not ok:
            return False, err

        ok, err = validate_sample_count(min_samples)
        if not ok:
            return False, err

        # Hồ sơ bị máy chủ trung tâm từ chối không được dùng nữa: dọn để đăng ký lại mã này
        if isinstance(self.store, VectorStore):
            locked = self.store.get_employee_meta(employee_id)
            if locked is not None and locked.get("lifecycle_state") == LIFECYCLE_LOCKED:
                self.delete_employee_data(employee_id)

        # Kiểm tra nhanh trước khi trích xuất embedding tốn tài nguyên
        if (
            embeddings is None
            and not allow_existing
            and not replace_existing
            and self._employee_exists_safe(employee_id)
        ):
            return False, (
                f"Mã nhân viên '{employee_id}' đã tồn tại. "
                f"Hãy dùng mã khác, hoặc xóa/thêm mẫu qua scripts/register_employee.py."
            )

        masked_embeddings: List[np.ndarray] = []
        if embeddings is not None:
            valid_embeddings = [e for e in embeddings if e is not None]
            failed_images = 0
        else:
            if not images:
                return False, "Không có ảnh nào được cung cấp"

            valid_embeddings = []
            failed_images = 0
            blurry_images = 0
            crowded_images = 0

            for i, img in enumerate(images):
                try:
                    faces = self.detector.detect(img, min_face_size=self.MIN_FACE_SIZE, raise_on_error=True)
                except FaceDetectionError as exc:
                    return False, f"{exc}. Hủy đăng ký, dữ liệu cũ được giữ nguyên."
                if len(faces) == 0:
                    logger.warning(f"Ảnh {i+1}: Không phát hiện khuôn mặt")
                    failed_images += 1
                    continue
                # Người nhỏ ở xa phía sau được bỏ qua; hai người ngang hàng thì từ chối
                face = pick_main_face(faces)
                if face is None:
                    logger.warning(
                        f"Ảnh {i+1}: Phát hiện {len(faces)} khuôn mặt — bỏ qua để tránh đăng ký nhầm người"
                    )
                    failed_images += 1
                    crowded_images += 1
                    continue

                if face.score < self.MIN_FACE_SCORE:
                    logger.warning(
                        f"Ảnh {i+1}: Khuôn mặt chất lượng thấp "
                        f"(score={face.score:.2f} < {self.MIN_FACE_SCORE})"
                    )
                    failed_images += 1
                    continue

                fe = self.recognizer.extract_embedding(img, face)
                if fe is None:
                    failed_images += 1
                    continue

                sharpness = face_sharpness(getattr(fe, "aligned_face", None))
                if sharpness is not None and sharpness < config.ENROLL_MIN_SHARPNESS:
                    logger.warning(
                        f"Ảnh {i+1}: Khuôn mặt quá mờ "
                        f"(độ nét={sharpness:.0f} < {config.ENROLL_MIN_SHARPNESS:.0f})"
                    )
                    failed_images += 1
                    blurry_images += 1
                    continue

                valid_embeddings.append(fe.embedding)
                if config.ENROLL_MASK_SAMPLES and len(masked_embeddings) < self.MASK_MAX_SAMPLES:
                    masked = self._masked_embedding(img, face)
                    if masked is not None:
                        masked_embeddings.append(masked)
                logger.debug(f"Ảnh {i+1}: Trích xuất embedding thành công")

            if count_identity_groups(valid_embeddings, config.ENROLL_MIN_SAMPLE_CONSISTENCY) > 1:
                return False, (
                    "Các ảnh đã chọn có vẻ thuộc về nhiều người khác nhau. "
                    "Hãy chọn ảnh của đúng một người cho mỗi mã nhân viên."
                )

        if len(valid_embeddings) < min_samples:
            total_in = len(embeddings) if embeddings is not None else len(images)
            msg = (
                f"Chỉ dùng được {len(valid_embeddings)}/{total_in} ảnh khuôn mặt "
                f"(cần đủ {min_samples}"
                + (f", {blurry_images} ảnh quá mờ" if embeddings is None and blurry_images else "")
                + (f", {crowded_images} ảnh có nhiều người" if embeddings is None and crowded_images else "")
                + "). "
                f"Hủy đăng ký, vui lòng thực hiện lại từ đầu."
            )
            return False, msg

        # Mẫu khẩu trang chỉ thêm vào sau khi các ảnh thật đã đạt mọi điều kiện
        valid_embeddings = valid_embeddings + masked_embeddings

        # Kiểm tra trùng ID, nhất quán metadata, stage thế hệ mới, kích hoạt nguyên tử và GC thế hệ cũ
        rollback_incomplete = False
        mutation_indeterminate = False
        use_generations = isinstance(self.store, VectorStore)
        try:
            with acquire_registration_lock():
                exists_now = self._employee_exists_safe(employee_id)
                if exists_now and not allow_existing and not replace_existing:
                    return False, (
                        f"Mã nhân viên '{employee_id}' đã tồn tại. "
                        f"Hãy dùng mã khác, hoặc xóa/thêm mẫu qua scripts/register_employee.py."
                    )

                old_point_ids: List[str] = []
                start_index = 0
                employee_uuid: Optional[str] = None
                existing_meta: Optional[dict] = (
                    self.store.get_employee_meta(employee_id) if use_generations else None
                )

                if use_generations and existing_meta is not None:
                    cur_state = existing_meta.get("lifecycle_state")
                    if cur_state in (LIFECYCLE_DELETING, LIFECYCLE_MIGRATION_FAILED, LIFECYCLE_UNCERTAIN):
                        return False, (
                            f"Nhân viên '{employee_id}' đang ở trạng thái '{cur_state}'. "
                            f"Cần hoàn tất khôi phục/xử lý trước khi đăng ký."
                        )

                if exists_now and (replace_existing or allow_existing):
                    existing_points = self.store.get_employee_points(employee_id)
                    if existing_points:
                        present_uuids = {
                            p.get("employee_uuid")
                            for p in existing_points
                            if p.get("employee_uuid")
                        }
                        missing_uuid = any(not p.get("employee_uuid") for p in existing_points)
                        if len(present_uuids) > 1 or (present_uuids and missing_uuid):
                            return False, (
                                f"Dữ liệu employee_uuid của '{employee_id}' không đồng nhất "
                                f"({sorted(present_uuids)}). Từ chối ghi để bảo vệ toàn vẹn dữ liệu."
                            )
                        if allow_existing and missing_uuid and not present_uuids:
                            return False, (
                                f"Nhân viên '{employee_id}' là dữ liệu legacy chưa có employee_uuid. "
                                f"Cần migration trước khi thêm mẫu để tránh trộn UUID."
                            )
                        if allow_existing:
                            existing_names = {
                                (p.get("full_name") or "").strip()
                                for p in existing_points
                                if p.get("full_name") is not None
                            }
                            if len(existing_names) > 1:
                                return False, (
                                    f"Dữ liệu full_name của '{employee_id}' không đồng nhất "
                                    f"({sorted(existing_names)}). Từ chối thêm mẫu."
                                )
                            if existing_names and full_name not in existing_names:
                                return False, (
                                    f"Tên '{full_name}' không khớp với tên hiện tại "
                                    f"({sorted(existing_names)}) của mã '{employee_id}'."
                                )
                        employee_uuid = next(iter(present_uuids)) if present_uuids else None

                    if replace_existing:
                        old_point_ids = [
                            p["point_id"] for p in existing_points if p.get("point_id")
                        ]
                    else:
                        start_index = len(existing_points)

                if use_generations:
                    for emb in valid_embeddings:
                        dup_match = self.store.find_duplicate_identity(
                            emb,
                            exclude_employee_id=employee_id,
                        )
                        if dup_match is not None:
                            dup_id = normalize_employee_id(dup_match.employee_id)
                            return False, (
                                f"Khuôn mặt này đã được đăng ký cho nhân viên "
                                f"'{dup_match.full_name}' ({dup_id}) (similarity={dup_match.similarity:.2f}). "
                                f"Không thể đăng ký cùng một khuôn mặt dưới hai mã nhân viên."
                            )

                if not use_generations:
                    # Fallback cho mock store trong unit test
                    add_kwargs = {
                        "employee_id": employee_id,
                        "full_name": full_name,
                        "embeddings": valid_embeddings,
                        "start_index": start_index,
                    }
                    if isinstance(employee_uuid, str) and employee_uuid:
                        add_kwargs["extra_payload"] = {"employee_uuid": employee_uuid}
                    point_ids = self.store.add_multiple_embeddings(**add_kwargs)
                elif allow_existing and exists_now:
                    # Nối mẫu vào thế hệ đang hoạt động và cập nhật digest/active_point_ids
                    emp_uuid_final = employee_uuid or (existing_meta or {}).get("employee_uuid") or str(uuid.uuid4())
                    target_gen = (existing_meta or {}).get("active_generation")
                    extra = {"employee_uuid": emp_uuid_final}
                    if target_gen:
                        extra["generation_id"] = target_gen
                    point_ids = self.store.add_multiple_embeddings(
                        employee_id=employee_id,
                        full_name=full_name,
                        embeddings=valid_embeddings,
                        start_index=start_index,
                        extra_payload=extra,
                    )
                    if existing_meta and target_gen:
                        all_active_ids = list(existing_meta.get("active_point_ids") or []) + list(point_ids)
                        digest, sorted_pids = self.store.verify_generation_points(
                            employee_id, target_gen, all_active_ids, expected_uuid=emp_uuid_final
                        )
                        updated_meta = dict(existing_meta)
                        updated_meta.update({
                            "active_point_ids": sorted_pids,
                            "expected_count": len(sorted_pids),
                            "generation_digest": digest,
                            "state_version": int(existing_meta.get("state_version", 1)) + 1,
                        })
                        self.store.upsert_employee_meta(employee_id, updated_meta)
                else:
                    # Đăng ký mới hoặc replace_existing theo mô hình generation-based
                    emp_uuid_final = employee_uuid or (existing_meta or {}).get("employee_uuid") or str(uuid.uuid4())
                    gen_id = str(uuid.uuid4())
                    op_id = str(uuid.uuid4())
                    lease_exp = (datetime.now(timezone.utc) + timedelta(seconds=120)).isoformat()
                    prev_ver = int((existing_meta or {}).get("state_version", 0))
                    old_gen = (existing_meta or {}).get("active_generation")
                    old_retired = list((existing_meta or {}).get("retired_generations") or [])

                    if not exists_now:
                        self.store.upsert_employee_meta(
                            employee_id,
                            {
                                "employee_id": employee_id,
                                "employee_uuid": emp_uuid_final,
                                "full_name": full_name,
                                "active_generation": None,
                                "active_point_ids": [],
                                "expected_count": 0,
                                "generation_digest": None,
                                "staging_generation": gen_id,
                                "staging_op_id": op_id,
                                "staging_expires_at": lease_exp,
                                "retired_generations": [],
                                "state_version": prev_ver + 1,
                                "lifecycle_state": LIFECYCLE_STAGING_NEW,
                                "last_committed_op_id": None,
                                "model_version": config.INSIGHTFACE_MODEL,
                            },
                        )
                    else:
                        stg_meta = dict(existing_meta or {})
                        stg_meta.update({
                            "employee_id": employee_id,
                            "employee_uuid": emp_uuid_final,
                            "staging_generation": gen_id,
                            "staging_op_id": op_id,
                            "staging_expires_at": lease_exp,
                            "state_version": prev_ver + 1,
                        })
                        self.store.upsert_employee_meta(employee_id, stg_meta)

                    point_ids = self.store.add_multiple_embeddings(
                        employee_id=employee_id,
                        full_name=full_name,
                        embeddings=valid_embeddings,
                        start_index=0,
                        extra_payload={"employee_uuid": emp_uuid_final, "generation_id": gen_id},
                    )

                    try:
                        digest, sorted_pids = self.store.verify_generation_points(
                            employee_id, gen_id, point_ids, expected_uuid=emp_uuid_final
                        )
                    except Exception:
                        for pid in point_ids:
                            try:
                                self.store.delete_point(pid)
                            except Exception:
                                pass
                        if not exists_now:
                            try:
                                self.store.delete_employee_meta(employee_id)
                            except Exception:
                                pass
                        raise

                    new_retired = old_retired + ([old_gen] if old_gen and old_gen != gen_id else [])
                    target_ver = prev_ver + 2
                    activated_payload = {
                        "employee_id": employee_id,
                        "employee_uuid": emp_uuid_final,
                        "full_name": full_name,
                        "active_generation": gen_id,
                        "active_point_ids": sorted_pids,
                        "expected_count": len(sorted_pids),
                        "generation_digest": digest,
                        "staging_generation": None,
                        "staging_op_id": None,
                        "staging_expires_at": None,
                        "retired_generations": new_retired,
                        "state_version": target_ver,
                        "lifecycle_state": LIFECYCLE_GENERATION_READY,
                        "last_committed_op_id": op_id,
                        "model_version": config.INSIGHTFACE_MODEL,
                    }

                    activated_confirmed = False
                    try:
                        self.store.upsert_employee_meta(employee_id, activated_payload)
                        activated_confirmed = True
                    except Exception as act_exc:
                        logger.warning(f"Lỗi khi kích hoạt metadata '{employee_id}', đọc lại để xác định trạng thái: {act_exc}")
                        try:
                            rb_meta = self.store.get_employee_meta(employee_id)
                        except Exception as rb_exc:
                            mutation_indeterminate = True
                            # Cố gắng đánh dấu uncertain nếu kết nối phục hồi tức thì, tuyệt đối không xóa dữ liệu
                            try:
                                unc_payload = dict(activated_payload)
                                unc_payload["active_generation"] = old_gen
                                unc_payload["lifecycle_state"] = LIFECYCLE_UNCERTAIN
                                unc_payload["state_version"] = target_ver + 1
                                self.store.upsert_employee_meta(employee_id, unc_payload)
                            except Exception:
                                pass
                            raise RuntimeError(
                                f"Kích hoạt và đọc lại metadata đều lỗi cho '{employee_id}': {rb_exc}"
                            ) from act_exc

                        if rb_meta and rb_meta.get("last_committed_op_id") == op_id:
                            activated_confirmed = True
                        else:
                            # Chưa kích hoạt: thế hệ cũ vẫn nguyên vẹn, dọn staging mới
                            for pid in point_ids:
                                try:
                                    self.store.delete_point(pid)
                                except Exception:
                                    pass
                            raise

                    # Bước GC thế hệ cũ chỉ chạy SAU KHI kích hoạt thế hệ mới đã được xác nhận
                    if activated_confirmed and replace_existing and old_point_ids:
                        try:
                            self.store.delete_points(old_point_ids)
                            # Hậu kiểm hậu GC: đảm bảo active generation vẫn nguyên vẹn và không sót old_point_ids
                            remaining_active = self.store.get_employee_points(employee_id)
                            if len(remaining_active) != len(point_ids) or len(remaining_active) < min_samples:
                                raise RuntimeError(
                                    f"Hậu kiểm active generation thất bại sau GC cho '{employee_id}'"
                                )
                            remaining_raw = self.store.get_all_employee_points_raw(employee_id)
                            leftover_old = {
                                p["point_id"] for p in remaining_raw if p.get("point_id") in set(old_point_ids)
                            }
                            if leftover_old:
                                raise RuntimeError(
                                    f"Còn sót {len(leftover_old)} point cũ sau GC cho '{employee_id}': {sorted(leftover_old)}"
                                )
                            # Cập nhật retired_generations đã sạch
                            if new_retired:
                                clean_meta = dict(activated_payload)
                                clean_meta["retired_generations"] = []
                                self.store.upsert_employee_meta(employee_id, clean_meta)
                        except Exception as gc_exc:
                            # Thế hệ mới ĐÃ kích hoạt hợp lệ — tuyệt đối KHÔNG rollback G_new!
                            logger.error(
                                f"GC thế hệ cũ của '{employee_id}' chưa hoàn tất ({gc_exc}); "
                                f"thế hệ mới '{gen_id}' vẫn đang hoạt động an toàn."
                            )
                            msg = (
                                f"Đã kích hoạt thế hệ mới cho '{employee_id}', nhưng dọn dẹp thế hệ cũ "
                                f"chưa hoàn tất ({gc_exc})."
                            )
                            self._last_registration_outcome = RegistrationOutcome(
                                status=RegistrationStatus.ACTIVATED_GC_INCOMPLETE,
                                ok=False,
                                message=msg,
                                employee_id=employee_id,
                                active_generation=gen_id,
                                retired_generations=list(new_retired),
                                warning=str(gc_exc),
                            )
                            return False, msg
        except Exception as exc:
            if rollback_incomplete or mutation_indeterminate:
                msg = (
                    f"CẢNH BÁO TRẠNG THÁI KHÔNG XÁC ĐỊNH / HOÀN TÁC CHƯA HOÀN TẤT "
                    f"cho '{employee_id}' ({exc}). Cần kiểm tra lại dữ liệu Qdrant ngay."
                )
                self._last_registration_outcome = RegistrationOutcome(
                    status=RegistrationStatus.INDETERMINATE,
                    ok=False,
                    message=msg,
                    employee_id=employee_id,
                    error=str(exc),
                )
            else:
                msg = f"Lỗi lưu dữ liệu vào Qdrant ({exc}). Đã hủy đăng ký, vui lòng thử lại từ đầu."
                self._last_registration_outcome = RegistrationOutcome(
                    status=RegistrationStatus.FAILED_NOT_ACTIVATED,
                    ok=False,
                    message=msg,
                    employee_id=employee_id,
                    error=str(exc),
                )
            logger.error(msg)
            return False, msg

        msg = (
            f"Đăng ký thành công nhân viên {full_name} ({employee_id}): "
            f"{len(point_ids)} mẫu được lưu"
            + (f" (có {len(masked_embeddings)} mẫu đeo khẩu trang)" if masked_embeddings else "")
            + (f", {failed_images} ảnh bị bỏ qua" if failed_images else "")
        )
        logger.success(msg)
        self._last_registration_outcome = RegistrationOutcome(
            status=RegistrationStatus.ACTIVATED,
            ok=True,
            message=msg,
            employee_id=employee_id,
            active_generation=locals().get("gen_id"),
        )
        return True, msg

    def register_employee_structured(
        self,
        employee_id: str,
        full_name: str,
        images: List[np.ndarray],
        min_samples: int = 1,
        embeddings: Optional[List[np.ndarray]] = None,
        allow_existing: bool = False,
        replace_existing: bool = False,
    ) -> RegistrationOutcome:
        """
        Đăng ký / thay thế nhân viên và trả về RegistrationOutcome có cấu trúc.
        """
        self._last_registration_outcome = None
        ok, msg = self.register_employee(
            employee_id=employee_id,
            full_name=full_name,
            images=images,
            min_samples=min_samples,
            embeddings=embeddings,
            allow_existing=allow_existing,
            replace_existing=replace_existing,
        )
        outcome = getattr(self, "_last_registration_outcome", None)
        if isinstance(outcome, RegistrationOutcome):
            return outcome
        norm_id = normalize_employee_id(employee_id) if isinstance(employee_id, str) else ""
        if ok:
            return RegistrationOutcome(
                status=RegistrationStatus.ACTIVATED,
                ok=True,
                message=msg,
                employee_id=norm_id,
            )
        return RegistrationOutcome(
            status=RegistrationStatus.FAILED_NOT_ACTIVATED,
            ok=False,
            message=msg,
            employee_id=norm_id,
            error=msg,
        )

    def register_from_folder(
        self,
        employee_id: str,
        full_name: str,
        folder_path: str,
        allow_existing: bool = False,
        replace_existing: bool = False,
    ) -> Tuple[bool, str]:
        """
        Đăng ký nhân viên từ thư mục chứa ảnh.
        Tự động đọc tất cả file .jpg, .jpeg, .png, .bmp, .webp trong thư mục.
        """
        folder = Path(folder_path)
        if not folder.exists():
            return False, f"Thư mục không tồn tại: {folder_path}"

        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        image_paths = [
            p for p in folder.iterdir()
            if p.suffix.lower() in image_exts
        ]

        if not image_paths:
            return False, f"Không tìm thấy ảnh trong thư mục: {folder_path}"

        images = []
        for p in sorted(image_paths):
            img = FaceDetector.preprocess_image(str(p))
            if img is not None:
                images.append(img)

        logger.info(
            f"Đăng ký {full_name} ({employee_id}) "
            f"từ {len(images)} ảnh trong {folder_path}"
        )

        return self.register_employee(
            employee_id,
            full_name,
            images,
            allow_existing=allow_existing,
            replace_existing=replace_existing,
        )

    def delete_employee_data(
        self,
        employee_id: str,
        data_dir: Optional[str] = None,
    ) -> Tuple[int, bool]:
        """
        Xóa dữ liệu sinh trắc học của nhân viên (vector Qdrant + thư mục ảnh thô),
        nhưng giữ nguyên lịch sử chấm công trong SQLite.

        Returns:
            (deleted_vector_count, deleted_image_dir)
        """
        if not self._initialized:
            self.initialize()

        ok, err = validate_employee_id(employee_id)
        if not ok:
            raise ValueError(err)
        norm_id = normalize_employee_id(employee_id)

        with acquire_registration_lock():
            if isinstance(self.store, VectorStore):
                existing_meta = self.store.get_employee_meta(norm_id)
                del_meta = dict(existing_meta or {"employee_id": norm_id})
                del_meta.update({
                    "employee_id": norm_id,
                    "lifecycle_state": LIFECYCLE_DELETING,
                    "active_generation": None,
                    "staging_generation": None,
                    "state_version": int((existing_meta or {}).get("state_version", 0)) + 1,
                })
                self.store.upsert_employee_meta(norm_id, del_meta)

            deleted_vectors = self.store.delete_employee(norm_id)

            if isinstance(self.store, VectorStore):
                remaining_raw = self.store.get_all_employee_points_raw(norm_id)
                if not remaining_raw:
                    self.store.delete_employee_meta(norm_id)

            deleted_imgs = delete_employee_images(norm_id, data_dir=data_dir)
        return deleted_vectors, deleted_imgs

    # ------------------------------------------------------------------
    # HIỂN THỊ KẾT QUẢ
    # ------------------------------------------------------------------

    def draw_results(
        self,
        frame: np.ndarray,
        frame_result: FrameResult,
        show_similarity: bool = True,
        show_fps: bool = True,
    ) -> np.ndarray:
        """
        Vẽ kết quả nhận diện lên frame để hiển thị.

        Args:
            frame: Frame gốc từ camera.
            frame_result: Kết quả từ process_frame().
            show_similarity: Hiển thị similarity score.
            show_fps: Hiển thị FPS ước tính.

        Returns:
            Frame đã vẽ annotation.
        """
        output = frame.copy()
        from core.font_utils import put_text_vi, put_text_box_vi, measure_text

        for res in frame_result.results:
            x1, y1, x2, y2 = res.detected_face.bbox
            color = res.label_color

            # Bounding box
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

            # Nhãn tên + similarity — dùng Pillow để hỗ trợ tiếng Việt
            if show_similarity and res.is_recognized:
                label = f"{res.full_name}  {res.similarity:.2f}"
            else:
                label = res.display_label

            tw, th = measure_text(label, size=20)
            # Nền cho text
            cv2.rectangle(
                output,
                (x1, y1 - th - 12),
                (x1 + tw + 10, y1),
                color, -1,
            )
            put_text_vi(output, label, (x1 + 4, y1 - th - 8), size=20, color=(0, 0, 0))

        # Thông tin tổng quan góc trên trái
        info_lines = [
            f"Faces: {frame_result.face_count}",
            f"Recognized: {frame_result.recognized_count}",
        ]
        if show_fps and frame_result.frame_time_ms > 0:
            fps = 1000 / frame_result.frame_time_ms
            info_lines.append(f"FPS: {fps:.1f}")

        for i, line in enumerate(info_lines):
            cv2.putText(
                output, line,
                (10, 25 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
            )

        return output

    # ------------------------------------------------------------------
    # TIỆN ÍCH
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        """Thông tin tổng quan về trạng thái hệ thống."""
        employees = self.store.get_all_employees()
        return {
            "total_employees": len(employees),
            "total_vectors": self.store.count(),
            "model": config.INSIGHTFACE_MODEL,
            "threshold": config.SIMILARITY_THRESHOLD,
            "collection": config.QDRANT_COLLECTION,
            "employees": employees,
        }

    def close(self) -> None:
        """Giải phóng tài nguyên pipeline (đặc biệt là Qdrant Local client lock)."""
        if self.store is not None:
            self.store.close()
        self._initialized = False

    def __repr__(self) -> str:
        status = "ready" if self._initialized else "not initialized"
        return (
            f"FaceRecognitionPipeline("
            f"model={config.INSIGHTFACE_MODEL}, "
            f"threshold={config.SIMILARITY_THRESHOLD}, "
            f"status={status})"
        )
