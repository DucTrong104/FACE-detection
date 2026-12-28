"""Đăng ký khuôn mặt trực tiếp từ camera: hướng dẫn nhìn thẳng, quay trái, quay phải rồi tự chụp."""

import threading
import time
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Callable, List, Optional, Sequence

import numpy as np
from loguru import logger

from application.resources.resource_container import ResourceContainer
from application.workers.camera_worker import CameraWorker
from core.config import config
from core.face_detector import pick_main_face
from core.face_quality import LightingMonitor, face_sharpness, lighting_issue
from core.liveness import LivenessChallenge


class EnrollPose(str, Enum):
    CENTER = "center"
    LEFT = "left"
    RIGHT = "right"


ENROLL_STEPS = (EnrollPose.CENTER, EnrollPose.CENTER, EnrollPose.LEFT, EnrollPose.RIGHT)

_POSE_TEXT = {
    EnrollPose.CENTER: "Nhìn thẳng vào camera",
    EnrollPose.LEFT: "Quay đầu nhẹ sang TRÁI của bạn",
    EnrollPose.RIGHT: "Quay đầu nhẹ sang PHẢI của bạn",
}


@dataclass(frozen=True)
class EnrollProgress:
    captured: int
    total: int
    message: str
    done: bool = False
    mirror_suspected: bool = False
    lighting: str = ""


class EnrollmentGuide:
    """Quyết định khung hình nào đủ tốt để lấy làm mẫu. Không phụ thuộc camera hay model."""

    CENTER_YAW = 0.10
    TURN_MIN = 0.15
    TURN_MAX = 0.50
    MIN_FACE_WIDTH = 110
    MIN_GAP_SEC = 0.6
    STABLE_FRAMES = 2

    def __init__(self, steps: Sequence[EnrollPose] = ENROLL_STEPS):
        self.steps = tuple(steps)
        self.captured = 0
        self._stable = 0
        self._last_capture = float("-inf")
        self._first_turn: Optional[tuple] = None

    @property
    def done(self) -> bool:
        return self.captured >= len(self.steps)

    @property
    def mirror_suspected(self) -> bool:
        """Hướng quay đầu tiên ngược với yêu cầu: camera lật gương, hoặc người dùng quay nhầm."""
        if self._first_turn is None:
            return False
        pose, sign = self._first_turn
        return sign != (1 if pose == EnrollPose.LEFT else -1)

    def _progress(self, message: str) -> EnrollProgress:
        return EnrollProgress(
            self.captured, len(self.steps), message, self.done, self.done and self.mirror_suspected
        )

    def feed(self, faces: List[Any], sharpness: Callable[[Any], Optional[float]], now: float) -> tuple:
        """Trả về (EnrollProgress, có_chụp_khung_hình_này)."""
        if self.done:
            return self._progress("Đã chụp đủ ảnh."), False
        pose = self.steps[self.captured]
        problem = self._check(faces, pose, sharpness)
        if problem is not None:
            self._stable = 0
            return self._progress(problem), False
        self._stable += 1
        if self._stable < self.STABLE_FRAMES or now - self._last_capture < self.MIN_GAP_SEC:
            return self._progress("Giữ yên..."), False

        yaw = LivenessChallenge._compute_yaw_ratio(pick_main_face(faces).landmarks)
        if pose != EnrollPose.CENTER and self._first_turn is None:
            self._first_turn = (pose, 1 if yaw > 0 else -1)
        self.captured += 1
        self._stable = 0
        self._last_capture = now
        text = "Đã chụp đủ ảnh." if self.done else _POSE_TEXT[self.steps[self.captured]]
        return self._progress(text), True

    def _check(self, faces, pose, sharpness) -> Optional[str]:
        if not faces:
            return "Chưa thấy khuôn mặt. Hãy đứng trước camera"
        face = pick_main_face(faces)
        if face is None:
            return "Chỉ để một người trước camera"
        if face.bbox[2] - face.bbox[0] < self.MIN_FACE_WIDTH:
            return "Hãy tiến lại gần camera hơn"
        yaw = LivenessChallenge._compute_yaw_ratio(face.landmarks)
        if yaw is None or face.score < config.ENROLL_MIN_FACE_SCORE:
            return "Ảnh chưa rõ. Hãy đứng nơi đủ sáng"
        if pose == EnrollPose.CENTER:
            if abs(yaw) >= self.CENTER_YAW:
                return _POSE_TEXT[pose]
        else:
            if abs(yaw) > self.TURN_MAX:
                return "Quay ít lại một chút"
            if abs(yaw) < self.TURN_MIN:
                return _POSE_TEXT[pose]
            if self._first_turn is not None and (yaw > 0) == (self._first_turn[1] > 0):
                return _POSE_TEXT[pose]
        sharp = sharpness(face)
        if sharp is not None and sharp < config.ENROLL_MIN_SHARPNESS:
            return "Ảnh bị mờ. Hãy giữ yên"
        return None


class EnrollmentWorker:
    """Mở camera với quyền 'enrollment', phát hiện mặt trên luồng riêng và gom ảnh mẫu."""

    def __init__(
        self,
        resources: ResourceContainer,
        on_frame_payload: Callable[[Any], None],
        on_progress: Callable[[EnrollProgress], None],
        on_error: Callable[[str], None],
        guide: Optional[EnrollmentGuide] = None,
    ):
        self._res = resources
        self._on_progress = on_progress
        self._on_error = on_error
        self._guide = guide or EnrollmentGuide()
        self.images: List[np.ndarray] = []
        self._lighting = LightingMonitor()
        self._lock = threading.Lock()
        self._pending: Any = None
        self._new_frame = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        # Kiosk có thể cần một lúc để trả camera nên cho phép thử lại vài lần
        self._camera = CameraWorker(
            resources,
            owner="enrollment",
            on_raw_frame=self._submit,
            on_frame_payload=on_frame_payload,
            on_error=on_error,
            auto_reconnect=True,
            reconnect_interval_sec=0.7,
            max_reconnect_attempts=5,
        )

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name="EnrollmentWorker")
        self._thread.start()
        self._camera.start()

    def stop(self) -> None:
        self._stop.set()
        self._new_frame.set()
        self._camera.stop()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _submit(self, frame: np.ndarray, _ts: float, _seq: int) -> None:
        with self._lock:
            self._pending = frame.copy()
        self._new_frame.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            if not self._new_frame.wait(0.2):
                continue
            self._new_frame.clear()
            with self._lock:
                frame, self._pending = self._pending, None
            if frame is None or self._stop.is_set():
                continue
            try:
                pipeline = self._res.pipeline
                faces = pipeline.detector.detect(frame, raise_on_error=True)
                progress, take = self._guide.feed(
                    faces,
                    lambda face: face_sharpness(pipeline.recognizer.align_face(frame, face.landmarks)),
                    time.monotonic(),
                )
                aligned = pipeline.recognizer.align_face(frame, faces[0].landmarks) if faces else None
                progress = replace(progress, lighting=self._lighting.update(lighting_issue(frame, aligned)))
            except Exception as exc:
                logger.exception(f"Lỗi khi chụp ảnh đăng ký: {exc}")
                self._on_error(str(exc))
                return
            if take:
                self.images.append(frame)
            self._on_progress(progress)
            if progress.done:
                return
