"""Structured DTOs, enums, and geometry helpers for Phase 3 Kiosk & Camera pipeline.

Kept free of core infrastructure (`sqlite3`, `qdrant_client`, `cv2`, `core.pipeline`) and
UI toolkit imports so workers, controllers, and `ui/kiosk/` share one typed contract.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

PRIORITY_ZONE_WIDTH_RATIO: float = 0.40
PRIORITY_ZONE_HEIGHT_RATIO: float = 0.55


class KioskFaceStatus(str, Enum):
    """Structured per-face recognition status exposed to Kiosk UI."""

    RECOGNIZED = "recognized"
    UNKNOWN = "unknown"
    LOW_QUALITY = "low_quality"
    AMBIGUOUS = "ambiguous"
    QDRANT_UNAVAILABLE = "qdrant_unavailable"
    METADATA_UNAVAILABLE = "metadata_unavailable"
    GENERATION_INCONSISTENT = "generation_inconsistent"
    ERROR = "error"


class WorkerErrorCode(str, Enum):
    """Structured worker/backend fault codes for non-crashing UI warnings."""

    NONE = "none"
    CAMERA_OPEN_FAILED = "camera_open_failed"
    CAMERA_DISCONNECTED = "camera_disconnected"
    CAMERA_IN_USE = "camera_in_use"
    QDRANT_UNAVAILABLE = "qdrant_unavailable"
    METADATA_UNAVAILABLE = "metadata_unavailable"
    GENERATION_INCONSISTENT = "generation_inconsistent"
    RECOGNITION_ERROR = "recognition_error"
    BACKEND_NOT_INITIALIZED = "backend_not_initialized"
    ATTENDANCE_DB_ERROR = "attendance_db_error"
    UNKNOWN_ERROR = "unknown_error"


class CameraState(str, Enum):
    """Lifecycle state of the background camera capture worker."""

    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    RECONNECTING = "reconnecting"
    ERROR = "error"


class LivenessPhase(str, Enum):
    """Structured state of the challenge-response liveness check."""

    INACTIVE = "inactive"
    CHALLENGE_ACTIVE = "challenge_active"
    PASSED = "passed"
    TIMED_OUT = "timed_out"
    RETURN_CENTER = "return_center"
    SPOOF_SUSPECTED = "spoof_suspected"
    LOCKED = "locked"
    TOO_DARK = "too_dark"


class KioskLightingStatus(str, Enum):
    """Display-safe lighting/quality status exposed to Kiosk UI."""

    NORMAL = "normal"
    LOW_LIGHT = "low_light"
    TOO_DARK = "too_dark"
    BLURRY = "blurry"
    GLARE = "glare"


class AttendanceBlockReason(str, Enum):
    """Structured reason explaining why check-in/check-out is currently blocked."""

    NONE = "none"
    CAMERA_NOT_READY = "camera_not_ready"
    BACKEND_ERROR = "backend_error"
    NO_FACE_IN_ZONE = "no_face_in_zone"
    TOO_DARK = "too_dark"
    BLURRY = "blurry"
    LOW_QUALITY_FACE = "low_quality_face"
    FACE_UNKNOWN = "face_unknown"
    FACE_AMBIGUOUS = "face_ambiguous"
    LIVENESS_PENDING = "liveness_pending"
    LIVENESS_RETURN_CENTER = "liveness_return_center"
    LIVENESS_SPOOF_SUSPECTED = "liveness_spoof_suspected"
    LIVENESS_LOCKED = "liveness_locked"
    LIVENESS_TIMED_OUT = "liveness_timed_out"
    PENDING_CONFIRMATION = "pending_confirmation"
    SUBMITTING = "submitting"


class LivenessChallengeKind(str, Enum):
    """Supported liveness challenge types."""

    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    MOVE_CLOSER = "move_closer"


class AttendanceAction(str, Enum):
    """Explicit attendance intent submitted by the user."""

    CHECK_IN = "check_in"
    CHECK_OUT = "check_out"


class KioskSessionState(str, Enum):
    """Intent-based attendance state machine states."""

    IDLE = "idle"
    TRACKING = "tracking"
    PENDING_CONFIRM = "pending_confirm"


class AttendanceFeedbackStatus(str, Enum):
    """Structured outcome of an attendance submission or cancellation."""

    NONE = "none"
    SUCCESS = "success"
    REJECTED = "rejected"
    ERROR = "error"
    CANCELLED = "cancelled"


class CancelReason(str, Enum):
    """Structured reason why a pending confirmation was cancelled."""

    NONE = "none"
    USER_CANCELLED = "user_cancelled"
    FACE_LOST = "face_lost"
    IDENTITY_CHANGED = "identity_changed"
    BBOX_DISCONTINUITY = "bbox_discontinuity"
    STALE_RESULT = "stale_result"
    LIVENESS_LOST = "liveness_lost"
    SERVICE_ERROR = "service_error"


@dataclass(frozen=True)
class PriorityZoneRect:
    """Centered Priority Zone rectangle in pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    frame_w: int
    frame_h: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    def mirrored(self) -> "PriorityZoneRect":
        nx1 = max(0, self.frame_w - self.x2)
        nx2 = min(self.frame_w, self.frame_w - self.x1)
        return PriorityZoneRect(
            x1=nx1,
            y1=self.y1,
            x2=nx2,
            y2=self.y2,
            frame_w=self.frame_w,
            frame_h=self.frame_h,
        )


def compute_priority_zone_rect(
    frame_w: int,
    frame_h: int,
    width_ratio: float = PRIORITY_ZONE_WIDTH_RATIO,
    height_ratio: float = PRIORITY_ZONE_HEIGHT_RATIO,
) -> PriorityZoneRect:
    """Compute the fixed centered Priority Zone (default 40% width x 55% height)."""
    w = max(0, int(frame_w))
    h = max(0, int(frame_h))
    zw = int(round(w * width_ratio))
    zh = int(round(h * height_ratio))
    x1 = (w - zw) // 2
    y1 = (h - zh) // 2
    return PriorityZoneRect(
        x1=x1,
        y1=y1,
        x2=x1 + zw,
        y2=y1 + zh,
        frame_w=w,
        frame_h=h,
    )


def normalize_bbox(bbox: Sequence[float]) -> Tuple[int, int, int, int]:
    return (int(round(float(bbox[0]))), int(round(float(bbox[1]))), int(round(float(bbox[2]))), int(round(float(bbox[3]))))


def mirror_bbox(bbox: Sequence[float], frame_w: int) -> Tuple[int, int, int, int]:
    """Mirror [x1, y1, x2, y2] horizontally for mirrored Kiosk display."""
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    nx1 = max(0.0, float(frame_w) - x2)
    nx2 = min(float(frame_w), float(frame_w) - x1)
    return (int(round(nx1)), int(round(y1)), int(round(nx2)), int(round(y2)))


def bbox_area(bbox: Sequence[float]) -> float:
    return max(0.0, float(bbox[2]) - float(bbox[0])) * max(0.0, float(bbox[3]) - float(bbox[1]))


def bbox_iou(b1: Sequence[float], b2: Sequence[float]) -> float:
    x1 = max(float(b1[0]), float(b2[0]))
    y1 = max(float(b1[1]), float(b2[1]))
    x2 = min(float(b1[2]), float(b2[2]))
    y2 = min(float(b1[3]), float(b2[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = bbox_area(b1) + bbox_area(b2) - inter
    return inter / union if union > 0.0 else 0.0


def is_bbox_center_in_zone(bbox: Sequence[float], zone: PriorityZoneRect) -> bool:
    cx = (float(bbox[0]) + float(bbox[2])) / 2.0
    cy = (float(bbox[1]) + float(bbox[3])) / 2.0
    return zone.x1 <= cx <= zone.x2 and zone.y1 <= cy <= zone.y2


@dataclass(frozen=True)
class KioskFaceItem:
    """Display-safe per-face metadata (never contains biometric embeddings)."""

    bbox: Tuple[int, int, int, int]
    display_bbox: Tuple[int, int, int, int]
    status: KioskFaceStatus
    employee_id: Optional[str] = None
    full_name: Optional[str] = None
    similarity: float = 0.0
    is_in_priority_zone: bool = False
    is_selected: bool = False
    error_code: WorkerErrorCode = WorkerErrorCode.NONE
    error_message: Optional[str] = None
    processing_time_ms: float = 0.0


@dataclass(frozen=True)
class PriorityZoneState:
    """Priority Zone selection snapshot for one recognition packet."""

    zone: PriorityZoneRect
    selected_employee_id: Optional[str] = None
    selected_full_name: Optional[str] = None
    selected_bbox: Optional[Tuple[int, int, int, int]] = None
    selected_display_bbox: Optional[Tuple[int, int, int, int]] = None
    eligible_count: int = 0
    grace_holding: bool = False
    missing_frames: int = 0
    grace_frames: int = 3


@dataclass(frozen=True)
class LivenessSnapshot:
    """Challenge-response liveness state snapshot."""

    phase: LivenessPhase = LivenessPhase.INACTIVE
    challenge: Optional[LivenessChallengeKind] = None
    employee_id: Optional[str] = None
    remaining_sec: float = 0.0
    timeout_sec: float = 8.0
    passed: bool = False
    timed_out: bool = False
    wrong_turn: bool = False
    too_dark: bool = False
    low_light: bool = False
    too_close: bool = False
    step: int = 1
    total_steps: int = 1
    turn_progress: float = 0.0
    completed: Tuple[LivenessChallengeKind, ...] = ()


@dataclass(frozen=True)
class WorkerErrorEvent:
    """Structured error event emitted by CameraWorker, RecognitionWorker, or KioskController."""

    code: WorkerErrorCode
    detail: str
    recoverable: bool = True
    timestamp: float = 0.0


@dataclass
class CameraFramePayload:
    """Display-ready camera frame payload emitted to Kiosk UI."""

    frame_rgb: Optional[np.ndarray]
    frame_w: int
    frame_h: int
    timestamp: float
    sequence_number: int


@dataclass
class RecognitionPacket:
    """Structured recognition + Priority Zone + Liveness output emitted by RecognitionWorker."""

    timestamp: float
    sequence_number: int
    frame_w: int
    frame_h: int
    frame_time_ms: float = 0.0
    faces: List[KioskFaceItem] = field(default_factory=list)
    priority_zone: Optional[PriorityZoneState] = None
    liveness: LivenessSnapshot = field(default_factory=LivenessSnapshot)
    lighting_status: KioskLightingStatus = KioskLightingStatus.NORMAL
    ambient_luma: Optional[float] = None
    roi_luma: Optional[float] = None
    blur_score: Optional[float] = None
    low_light_enhanced: bool = False
    error_code: WorkerErrorCode = WorkerErrorCode.NONE
    error_detail: str = ""
    raw_selected_face: Any = field(default=None, repr=False)
    lighting: str = ""
    frame: Any = field(default=None, repr=False)  # khung hình gốc, để lưu ảnh khi bị gắn cờ


@dataclass(frozen=True)
class PendingConfirmation:
    """Final confirmation details displayed before committing attendance."""

    employee_id: str
    full_name: str
    action: AttendanceAction
    similarity: float
    requested_at: float


@dataclass(frozen=True)
class AttendanceFeedback:
    """Structured attendance result or cancellation feedback for the UI."""

    status: AttendanceFeedbackStatus = AttendanceFeedbackStatus.NONE
    action: Optional[AttendanceAction] = None
    employee_id: Optional[str] = None
    full_name: Optional[str] = None
    timestamp_str: str = ""
    work_duration: str = ""
    error_code: Optional[str] = None
    message: str = ""
    cancel_reason: CancelReason = CancelReason.NONE
    created_at: float = 0.0


@dataclass
class KioskUIState:
    """Complete enum-driven snapshot consumed by KioskWindow."""

    camera_state: CameraState = CameraState.STOPPED
    session_state: KioskSessionState = KioskSessionState.IDLE
    priority_zone: Optional[PriorityZoneState] = None
    liveness: LivenessSnapshot = field(default_factory=LivenessSnapshot)
    faces: List[KioskFaceItem] = field(default_factory=list)
    selected_employee_id: Optional[str] = None
    selected_full_name: Optional[str] = None
    selected_similarity: float = 0.0
    can_check_in: bool = False
    can_check_out: bool = False
    pending_confirmation: Optional[PendingConfirmation] = None
    feedback: AttendanceFeedback = field(default_factory=AttendanceFeedback)
    camera_error: Optional[WorkerErrorEvent] = None
    backend_error: Optional[WorkerErrorEvent] = None
    last_result_timestamp: Optional[float] = None
    last_sequence_number: int = 0
    fps: float = 0.0
    capture_fps: float = 0.0
    lighting_status: KioskLightingStatus = KioskLightingStatus.NORMAL
    block_reason: AttendanceBlockReason = AttendanceBlockReason.NO_FACE_IN_ZONE
    ambient_luma: Optional[float] = None
    roi_luma: Optional[float] = None
    blur_score: Optional[float] = None
    require_liveness: bool = True
    is_submitting: bool = False
    auto_attendance: bool = False
    already_recorded: bool = False
    lighting: str = ""
    state_version: int = 0
