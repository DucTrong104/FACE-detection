"""Attendance Kiosk controller sharing the single ResourceContainer."""

import threading
import time
from typing import Any, Dict, List, Optional, Union

import numpy as np
from loguru import logger

from application.resources.resource_container import ResourceContainer
from application.services.alert_service import AlertService
from application.services.attendance_service import AttendanceService
from application.services.models import ServiceResult
from application.services.recognition_service import RecognitionService
from application.services.system_service import SystemService
from application.workers.camera_worker import CameraWorker
from application.workers.kiosk_models import (
    AttendanceAction,
    AttendanceBlockReason,
    AttendanceFeedback,
    AttendanceFeedbackStatus,
    CameraState,
    CancelReason,
    KioskFaceItem,
    KioskFaceStatus,
    KioskLightingStatus,
    KioskSessionState,
    KioskUIState,
    LivenessPhase,
    LivenessSnapshot,
    PendingConfirmation,
    PriorityZoneState,
    RecognitionPacket,
    WorkerErrorCode,
    WorkerErrorEvent,
    bbox_iou,
)
from application.workers.kiosk_signals import KioskSignals
from application.workers.recognition_worker import KioskPriorityZoneSelector, RecognitionWorker
from core.attendance_alerts import SuspicionMonitor
from core.attendance_session import IntentAttendanceSession, SessionState
from core.config import config
from core.liveness import LivenessChallenge
from core.pipeline import FrameResult, RecognitionStatus

_SESSION_STATE_MAP = {
    SessionState.IDLE: KioskSessionState.IDLE,
    SessionState.TRACKING: KioskSessionState.TRACKING,
    SessionState.PENDING_CONFIRM: KioskSessionState.PENDING_CONFIRM,
}

_CAMERA_ERROR_CODES = frozenset({
    WorkerErrorCode.CAMERA_OPEN_FAILED,
    WorkerErrorCode.CAMERA_DISCONNECTED,
    WorkerErrorCode.CAMERA_IN_USE,
})


def _coerce_action(action: Union[AttendanceAction, str]) -> Optional[AttendanceAction]:
    if isinstance(action, AttendanceAction):
        return action
    if isinstance(action, str):
        norm = action.strip().lower()
        for item in AttendanceAction:
            if item.value == norm:
                return item
    return None

# Người vừa chấm công phải rời khung hình ít nhất chừng này giây mới được xét lượt mới
_AUTO_REARM_SEC = 2.0


class KioskController:
    """Sole orchestrator between `ui/kiosk/`, `application/workers/`, and `application/services/`.

    Enforces:
      - Single shared `ResourceContainer` across camera, recognition, and attendance.
      - Sequence & timestamp staleness rejection.
      - Priority Zone (40% x 55%) tracking & Liveness Challenge-Response gating.
      - Intent-based attendance (`CHECK_IN` / `CHECK_OUT`) with Final Confirmation.
      - Immediate auto-cancellation when face tracking is lost, bbox continuity breaks,
        or recognized identity changes.
      - Pure enum/status branching (no Vietnamese strings in business logic).
    """

    def __init__(
        self,
        resources: ResourceContainer,
        require_liveness: bool = True,
        max_stale_sec: float = 1.5,
        min_iou: float = 0.25,
        liveness_timeout_sec: Optional[float] = None,
        grace_frames: int = 3,
        switch_frames: int = 3,
        area_ratio: float = 1.25,
        camera_source: Any = None,
        auto_reconnect_camera: bool = False,
        max_camera_read_failures: int = 5,
        liveness_steps: Optional[int] = None,
        auto_attendance: bool = False,
    ):
        if liveness_timeout_sec is None:
            liveness_timeout_sec = config.LIVENESS_TIMEOUT_SEC
        self.resources = resources
        self.system = SystemService(resources)
        self.recognition = RecognitionService(resources)
        self.attendance = AttendanceService(resources)
        self.alerts = AlertService(resources)

        self._require_liveness = bool(require_liveness)
        self._auto_attendance = bool(auto_attendance)
        # Người vừa được tự chấm công; phải rời khung hình rồi mới được xét lượt tiếp theo.
        self._recorded_id: Optional[str] = None
        self._recorded_seen_at: float = 0.0
        self._max_stale_sec = float(max_stale_sec)
        self._liveness_timeout_sec = float(liveness_timeout_sec)

        self.signals = KioskSignals()
        self.selector = KioskPriorityZoneSelector(
            grace_frames=grace_frames,
            switch_frames=switch_frames,
            area_ratio=area_ratio,
        )
        self.session = IntentAttendanceSession(
            max_stale_sec=max_stale_sec,
            min_iou=min_iou,
            require_liveness=require_liveness,
        )
        self.liveness = LivenessChallenge(
            timeout_sec=liveness_timeout_sec,
            mirrored_input=False,
            required_steps=config.LIVENESS_STEPS if liveness_steps is None else liveness_steps,
            real_score_threshold=config.ANTISPOOF_THRESHOLD,
            quick_score=config.LIVENESS_QUICK_SCORE or None,
            guard=config.LIVENESS_GUARD,
        )

        self.recognition_worker = RecognitionWorker(
            self.recognition,
            on_packet=self.handle_recognition_packet,
            on_error_event=self._on_worker_error,
            signals=self.signals,
            selector=self.selector,
            liveness=self.liveness,
            liveness_timeout_sec=liveness_timeout_sec,
            enable_liveness=self._require_liveness,
        )
        self.camera_worker = CameraWorker(
            self.resources,
            owner="kiosk",
            on_raw_frame=self._on_camera_raw_frame,
            on_error_event=self._on_worker_error,
            on_state_change=self._on_camera_state_change,
            signals=self.signals,
            source=camera_source,
            auto_reconnect=auto_reconnect_camera,
            max_consecutive_read_failures=max_camera_read_failures,
        )

        self._lock = threading.RLock()
        self._suspicion = SuspicionMonitor(config.ALERT_AFTER_FAILURES, config.ANTISPOOF_THRESHOLD)
        self._camera_state: CameraState = CameraState.STOPPED
        self._latest_faces: List[KioskFaceItem] = []
        self._latest_priority_zone: Optional[PriorityZoneState] = None
        self._latest_lighting: str = ""
        self._latest_liveness: LivenessSnapshot = LivenessSnapshot(
            phase=LivenessPhase.INACTIVE,
            timeout_sec=self._liveness_timeout_sec,
        )
        self._pending_confirmation: Optional[PendingConfirmation] = None
        self._feedback: AttendanceFeedback = AttendanceFeedback()
        self._camera_error: Optional[WorkerErrorEvent] = None
        self._backend_error: Optional[WorkerErrorEvent] = None
        self._last_result_timestamp: Optional[float] = None
        self._last_sequence_number: int = 0
        self._fps: float = 0.0
        self._capture_fps: float = 0.0
        self._avg_frame_interval: float = 0.0
        self._low_fps_streak: int = 0
        self._lighting_status: KioskLightingStatus = KioskLightingStatus.NORMAL
        self._ambient_luma: Optional[float] = None
        self._roi_luma: Optional[float] = None
        self._blur_score: Optional[float] = None
        self._last_diag_key: Optional[tuple] = None
        self._last_diag_log_ts: float = 0.0
        self._is_submitting: bool = False
        self._submit_thread: Optional[threading.Thread] = None
        self._state_version: int = 0

    # ------------------------------------------------------------------
    # Properties & State Snapshots
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self.camera_worker.is_running or self.recognition_worker.is_running

    @property
    def require_liveness(self) -> bool:
        return self._require_liveness

    @property
    def auto_fill_light(self) -> bool:
        return bool(config.KIOSK_FILL_LIGHT_AUTO)

    def is_backend_ready(self) -> bool:
        try:
            return bool(self.resources.is_initialized)
        except Exception:
            return False

    def refresh_backend_status(self, error_detail: Optional[str] = None) -> None:
        """Cập nhật trạng thái sẵn sàng backend khi ResourceContainer khởi tạo xong trên luồng nền."""
        changed = False
        with self._lock:
            if self.is_backend_ready():
                if self._backend_error is not None and self._backend_error.code == WorkerErrorCode.BACKEND_NOT_INITIALIZED:
                    self._backend_error = None
                    changed = True
            elif error_detail:
                self._backend_error = WorkerErrorEvent(
                    code=WorkerErrorCode.BACKEND_NOT_INITIALIZED,
                    detail=error_detail,
                    recoverable=True,
                    timestamp=time.time(),
                )
                changed = True
            ui_state = self._build_ui_state_locked() if changed else None
        if ui_state is not None:
            self._emit_state(ui_state)

    def get_ui_state(self) -> KioskUIState:
        with self._lock:
            return self._build_ui_state_locked(bump_version=False)

    def _effective_max_stale_sec_locked(self) -> float:
        """
        Giữ nguyên `max_stale_sec` ở FPS bình thường; khi webcam tự phơi sáng chậm (4–8 FPS)
        trong môi trường thiếu sáng, nới có giới hạn để không hủy nhầm phiên đang hoạt động,
        vẫn từ chối ngay camera treo / khung hình quá hạn.
        """
        if (
            self._low_fps_streak >= 2
            and self._avg_frame_interval >= 0.12
            and self._lighting_status in (KioskLightingStatus.LOW_LIGHT, KioskLightingStatus.BLURRY)
        ):
            return min(
                self._max_stale_sec + 1.0,
                max(self._max_stale_sec, 5.0 * self._avg_frame_interval + 1.0),
            )
        return self._max_stale_sec

    def _compute_block_reason_locked(
        self,
        session_state: KioskSessionState,
        selected_id: Optional[str],
        liveness_ready: bool,
    ) -> AttendanceBlockReason:
        if self._camera_error is not None or self._camera_state in (
            CameraState.STOPPED,
            CameraState.STARTING,
            CameraState.RECONNECTING,
            CameraState.ERROR,
        ):
            return AttendanceBlockReason.CAMERA_NOT_READY
        if self._backend_error is not None:
            return AttendanceBlockReason.BACKEND_ERROR
        if self._is_submitting:
            return AttendanceBlockReason.SUBMITTING
        if session_state == KioskSessionState.PENDING_CONFIRM:
            return AttendanceBlockReason.PENDING_CONFIRMATION

        if selected_id is None:
            if self._lighting_status == KioskLightingStatus.TOO_DARK:
                return AttendanceBlockReason.TOO_DARK
            in_zone = [f for f in self._latest_faces if f.is_in_priority_zone]
            if any(f.status == KioskFaceStatus.LOW_QUALITY for f in in_zone):
                if self._lighting_status == KioskLightingStatus.BLURRY:
                    return AttendanceBlockReason.BLURRY
                return AttendanceBlockReason.LOW_QUALITY_FACE
            if any(f.status == KioskFaceStatus.AMBIGUOUS for f in in_zone):
                return AttendanceBlockReason.FACE_AMBIGUOUS
            if any(f.status == KioskFaceStatus.UNKNOWN for f in in_zone):
                return AttendanceBlockReason.FACE_UNKNOWN
            return AttendanceBlockReason.NO_FACE_IN_ZONE

        if self._require_liveness and not liveness_ready:
            phase = self._latest_liveness.phase
            if phase == LivenessPhase.TOO_DARK or self._lighting_status == KioskLightingStatus.TOO_DARK:
                return AttendanceBlockReason.TOO_DARK
            if phase == LivenessPhase.SPOOF_SUSPECTED:
                return AttendanceBlockReason.LIVENESS_SPOOF_SUSPECTED
            if phase == LivenessPhase.LOCKED:
                return AttendanceBlockReason.LIVENESS_LOCKED
            if phase == LivenessPhase.TIMED_OUT:
                return AttendanceBlockReason.LIVENESS_TIMED_OUT
            if phase == LivenessPhase.RETURN_CENTER:
                return AttendanceBlockReason.LIVENESS_RETURN_CENTER
            return AttendanceBlockReason.LIVENESS_PENDING

        return AttendanceBlockReason.NONE

    def _log_diagnostics_locked(
        self,
        lighting: KioskLightingStatus,
        block_reason: AttendanceBlockReason,
    ) -> None:
        key = (lighting, block_reason)
        now_m = time.monotonic()
        if key == self._last_diag_key and (now_m - self._last_diag_log_ts) < 10.0:
            return
        if (
            lighting == KioskLightingStatus.NORMAL
            and block_reason in (
                AttendanceBlockReason.NONE,
                AttendanceBlockReason.CAMERA_NOT_READY,
                AttendanceBlockReason.NO_FACE_IN_ZONE,
            )
            and self._last_diag_key is None
        ):
            return
        self._last_diag_key = key
        self._last_diag_log_ts = now_m
        logger.info(
            f"KioskDiag | light={lighting.value} | block={block_reason.value} | "
            f"amb_Y={'n/a' if self._ambient_luma is None else f'{self._ambient_luma:.1f}'} | "
            f"roi_Y={'n/a' if self._roi_luma is None else f'{self._roi_luma:.1f}'} | "
            f"blur={'n/a' if self._blur_score is None else f'{self._blur_score:.1f}'} | "
            f"cap_fps={self._capture_fps:.1f}"
        )

    def _build_ui_state_locked(self, bump_version: bool = True) -> KioskUIState:
        if bump_version:
            self._state_version += 1
        session_state = _SESSION_STATE_MAP.get(self.session.state, KioskSessionState.IDLE)
        selected = self.session.selected_face
        selected_id = selected.employee_id if (selected is not None and selected.status == RecognitionStatus.RECOGNIZED) else None
        selected_name = selected.full_name if selected_id else None
        selected_sim = float(selected.similarity) if selected_id else 0.0

        liveness_ready = (
            not self._require_liveness
            or (
                selected_id is not None
                and self.session.liveness_passed_employee_id == selected_id
                and self.session.liveness_passed_bbox is not None
            )
        )
        can_intent = (
            session_state == KioskSessionState.TRACKING
            and selected_id is not None
            and liveness_ready
            and self._lighting_status != KioskLightingStatus.TOO_DARK
            and self._backend_error is None
            and not self._is_submitting
        )
        block_reason = self._compute_block_reason_locked(session_state, selected_id, liveness_ready)
        self._log_diagnostics_locked(self._lighting_status, block_reason)
        return KioskUIState(
            camera_state=self._camera_state,
            session_state=session_state,
            priority_zone=self._latest_priority_zone,
            liveness=self._latest_liveness,
            faces=list(self._latest_faces),
            selected_employee_id=selected_id,
            selected_full_name=selected_name,
            selected_similarity=selected_sim,
            can_check_in=can_intent,
            can_check_out=can_intent,
            pending_confirmation=self._pending_confirmation,
            feedback=self._feedback,
            camera_error=self._camera_error,
            backend_error=self._backend_error,
            last_result_timestamp=self._last_result_timestamp,
            last_sequence_number=self._last_sequence_number,
            fps=self._fps,
            capture_fps=self._capture_fps,
            lighting_status=self._lighting_status,
            block_reason=block_reason,
            ambient_luma=self._ambient_luma,
            roi_luma=self._roi_luma,
            blur_score=self._blur_score,
            require_liveness=self._require_liveness,
            is_submitting=self._is_submitting,
            auto_attendance=self._auto_attendance,
            already_recorded=selected_id is not None and selected_id == self._recorded_id,
            lighting=self._latest_lighting,
            state_version=self._state_version,
        )

    def _emit_state(self, ui_state: KioskUIState) -> None:
        try:
            self.signals.state_changed.emit(ui_state)
        except Exception as exc:
            logger.warning(f"KioskController state_changed emit error: {exc}")

    # ------------------------------------------------------------------
    # Worker Lifecycle Management
    # ------------------------------------------------------------------

    def start_kiosk(self, source: Any = None) -> bool:
        """Start background recognition and camera workers without blocking UI thread."""
        with self._lock:
            self._camera_error = None
            if not self.is_backend_ready():
                self._backend_error = WorkerErrorEvent(
                    code=WorkerErrorCode.BACKEND_NOT_INITIALIZED,
                    detail="Backend ResourceContainer has not been initialized.",
                    recoverable=True,
                    timestamp=time.time(),
                )
            else:
                self._backend_error = None
            if source is not None:
                self.camera_worker._source = source

        self.recognition_worker.start()
        self.camera_worker.start()

        with self._lock:
            ui_state = self._build_ui_state_locked()
        self._emit_state(ui_state)
        return True

    def reconnect_camera(self, timeout: float = 2.0) -> None:
        """Safely restart the camera worker after a disconnect or open failure."""
        with self._lock:
            self._camera_error = None
        if not self.recognition_worker.is_running:
            self.recognition_worker.start()
        self.camera_worker.reconnect(timeout=timeout)
        with self._lock:
            ui_state = self._build_ui_state_locked()
        self._emit_state(ui_state)

    def stop_kiosk(self, timeout: float = 2.0) -> bool:
        """Stop camera & recognition workers cleanly and wait for thread termination."""
        cam_ok = self.camera_worker.stop(timeout=timeout)
        rec_ok = self.recognition_worker.stop(timeout=timeout)

        submit_thread = None
        with self._lock:
            submit_thread = self._submit_thread
        if submit_thread is not None and submit_thread.is_alive():
            submit_thread.join(timeout=timeout)

        with self._lock:
            self._camera_state = CameraState.STOPPED
            self._pending_confirmation = None
            self._recorded_id = None
            self.session.cancel()
            ui_state = self._build_ui_state_locked()

        self._emit_state(ui_state)
        return bool(cam_ok and rec_ok)

    def shutdown(self, timeout: float = 2.0) -> bool:
        """Idempotent teardown invoked on window close or app quit."""
        ok = self.stop_kiosk(timeout=timeout)
        self.reset_session()
        return ok

    # ------------------------------------------------------------------
    # Worker Callbacks & Packet Ingestion
    # ------------------------------------------------------------------

    def _on_camera_raw_frame(self, frame_bgr: np.ndarray, ts: float, seq: int) -> None:
        if self.recognition_worker.is_running:
            self.recognition_worker.submit_frame(frame_bgr, captured_at=ts, sequence_number=seq)

    def _on_camera_state_change(self, new_state: CameraState) -> None:
        with self._lock:
            self._camera_state = new_state
            if new_state == CameraState.RUNNING:
                self._camera_error = None
            ui_state = self._build_ui_state_locked()
        self._emit_state(ui_state)

    def _on_worker_error(self, event: WorkerErrorEvent) -> None:
        cancelled_reason: Optional[CancelReason] = None
        feedback_to_emit: Optional[AttendanceFeedback] = None

        with self._lock:
            if event.code in _CAMERA_ERROR_CODES:
                self._camera_error = event
                if self.session.state == SessionState.PENDING_CONFIRM:
                    cancelled_reason = CancelReason.FACE_LOST
                    self._cancel_pending_locked(cancelled_reason, event.timestamp or time.time())
                    feedback_to_emit = self._feedback
            elif event.code != WorkerErrorCode.NONE:
                self._backend_error = event
                if self.session.state == SessionState.PENDING_CONFIRM:
                    cancelled_reason = CancelReason.SERVICE_ERROR
                    self._cancel_pending_locked(cancelled_reason, event.timestamp or time.time())
                    feedback_to_emit = self._feedback
            ui_state = self._build_ui_state_locked()

        if cancelled_reason is not None:
            self._emit_cancellation(cancelled_reason, feedback_to_emit)
        self._emit_state(ui_state)

    def handle_recognition_packet(
        self,
        packet: RecognitionPacket,
        now: Optional[float] = None,
    ) -> bool:
        """Consume a RecognitionPacket, enforce freshness, update state machine, and auto-cancel if broken."""
        cur_time = now if now is not None else time.time()
        cancelled_reason: Optional[CancelReason] = None
        feedback_to_emit: Optional[AttendanceFeedback] = None
        auto_employee: Optional[str] = None
        suspicion = None

        with self._lock:
            # 1. Reject out-of-order / duplicate sequence numbers
            if packet.sequence_number <= self._last_sequence_number:
                return False

            # 2. Reject stale capture timestamps (adaptive when healthy low-FPS auto-exposure is active)
            prev_ts = self._last_result_timestamp
            if prev_ts is not None and packet.timestamp > prev_ts:
                dt_cap = packet.timestamp - prev_ts
                if 0.01 <= dt_cap <= 1.0:
                    self._avg_frame_interval = (
                        dt_cap if self._avg_frame_interval <= 0.0
                        else (0.45 * dt_cap + 0.55 * self._avg_frame_interval)
                    )
                    self._capture_fps = min(120.0, 1.0 / self._avg_frame_interval)
                    if dt_cap >= 0.12:
                        self._low_fps_streak = min(10, self._low_fps_streak + 1)
                    else:
                        self._low_fps_streak = 0
            self._lighting_status = packet.lighting_status
            self._ambient_luma = packet.ambient_luma
            self._roi_luma = packet.roi_luma
            self._blur_score = packet.blur_score

            effective_stale = self._effective_max_stale_sec_locked()
            age_sec = cur_time - packet.timestamp
            if age_sec > effective_stale:
                self._last_sequence_number = packet.sequence_number
                if self.session.state == SessionState.PENDING_CONFIRM:
                    cancelled_reason = CancelReason.STALE_RESULT
                    self._cancel_pending_locked(cancelled_reason, cur_time)
                    feedback_to_emit = self._feedback
                ui_state = self._build_ui_state_locked()
                # Emit outside lock
                stale_rejected = True
            else:
                stale_rejected = False
                self._last_sequence_number = packet.sequence_number
                self._last_result_timestamp = packet.timestamp
                self._latest_faces = list(packet.faces)
                self._latest_priority_zone = packet.priority_zone
                self._latest_lighting = packet.lighting
                if packet.frame_time_ms > 0.0:
                    self._fps = min(120.0, 1000.0 / packet.frame_time_ms)

                if packet.error_code != WorkerErrorCode.NONE:
                    self._backend_error = WorkerErrorEvent(
                        code=packet.error_code,
                        detail=packet.error_detail,
                        recoverable=True,
                        timestamp=packet.timestamp,
                    )
                    if self.session.state == SessionState.PENDING_CONFIRM:
                        cancelled_reason = CancelReason.SERVICE_ERROR
                        self._cancel_pending_locked(cancelled_reason, cur_time)
                        feedback_to_emit = self._feedback
                    ui_state = self._build_ui_state_locked()
                else:
                    self._backend_error = None
                    was_pending = self.session.state == SessionState.PENDING_CONFIRM
                    prev_pending_emp = self.session.pending_employee_id
                    prev_pending_bbox = self.session.pending_bbox
                    prev_liveness_emp = self.session.liveness_passed_employee_id

                    selected_face = packet.raw_selected_face
                    grace_holding = bool(
                        packet.priority_zone is not None and packet.priority_zone.grace_holding
                    )

                    if grace_holding and not was_pending:
                        # Transient detector drop during TRACKING: hold state without resetting liveness.
                        self._latest_liveness = packet.liveness
                    else:
                        # Either we have a concrete selection/loss, or we are in PENDING_CONFIRM
                        # (where any disappearance must auto-cancel confirmation immediately).
                        effective_face = None if grace_holding else selected_face
                        self.session.update_tracking(effective_face, result_timestamp=packet.timestamp)

                        if effective_face is None:
                            self._latest_liveness = LivenessSnapshot(
                                phase=LivenessPhase.INACTIVE,
                                timeout_sec=self._liveness_timeout_sec,
                            )
                            if not grace_holding:
                                self.recognition_worker.reset_liveness()
                        elif not self._require_liveness:
                            self._latest_liveness = LivenessSnapshot(
                                phase=LivenessPhase.PASSED,
                                employee_id=effective_face.employee_id,
                                timeout_sec=self._liveness_timeout_sec,
                                passed=True,
                            )
                        else:
                            # Detect bbox discontinuity on previously passed liveness
                            continuity_broken = (
                                prev_liveness_emp is not None
                                and prev_liveness_emp == effective_face.employee_id
                                and self.session.liveness_passed_employee_id is None
                            )
                            if continuity_broken:
                                self.recognition_worker.reset_liveness()
                                self._latest_liveness = LivenessSnapshot(
                                    phase=LivenessPhase.INACTIVE,
                                    employee_id=effective_face.employee_id,
                                    timeout_sec=self._liveness_timeout_sec,
                                    passed=False,
                                )
                            elif (
                                packet.liveness.passed
                                and packet.liveness.employee_id == effective_face.employee_id
                            ):
                                if self.session.liveness_passed_employee_id != effective_face.employee_id:
                                    self.session.set_liveness_passed(
                                        effective_face.employee_id,
                                        effective_face.detected_face.bbox,
                                    )
                                self._latest_liveness = packet.liveness
                            else:
                                self.session.set_liveness_passed(None)
                                self._latest_liveness = packet.liveness

                        if was_pending and self.session.state != SessionState.PENDING_CONFIRM:
                            if effective_face is None:
                                cancelled_reason = CancelReason.FACE_LOST
                            elif effective_face.employee_id != prev_pending_emp:
                                cancelled_reason = CancelReason.IDENTITY_CHANGED
                            elif (
                                prev_pending_bbox is not None
                                and bbox_iou(prev_pending_bbox, effective_face.detected_face.bbox)
                                < self.session.min_iou
                            ):
                                cancelled_reason = CancelReason.BBOX_DISCONTINUITY
                            else:
                                cancelled_reason = CancelReason.LIVENESS_LOST
                            self._pending_confirmation = None
                            self._feedback = AttendanceFeedback(
                                status=AttendanceFeedbackStatus.CANCELLED,
                                cancel_reason=cancelled_reason,
                                created_at=cur_time,
                            )
                            feedback_to_emit = self._feedback
                            self._recorded_id = None

                    suspicion = self._check_suspicion_locked(packet)
                    if self._auto_attendance:
                        auto_employee = self._step_auto_locked(selected_face, grace_holding, packet.timestamp)
                    ui_state = self._build_ui_state_locked()

        if cancelled_reason is not None:
            self._emit_cancellation(cancelled_reason, feedback_to_emit)
        self._emit_state(ui_state)
        if auto_employee is not None:
            self._auto_record(auto_employee, cur_time)
        if suspicion is not None:
            saved = self.alerts.record(suspicion, packet.frame)
            logger.warning(f"Gắn cờ chấm công: {suspicion} | {'đã lưu' if saved.ok else saved.message}")
        return not stale_rejected

    def _check_suspicion_locked(self, packet: RecognitionPacket):
        """Lượt này có đáng ngờ không (giả mạo, hoặc thất bại quá nhiều lần)."""
        if not config.ALERTS_ENABLED:
            return None
        live = packet.liveness
        face = packet.raw_selected_face
        employee_id = live.employee_id or (face.employee_id if face is not None else None)
        if employee_id is not None and employee_id == self._recorded_id:
            return None  # vừa chấm công xong, còn đứng lại trước camera
        score = None
        if face is not None and self._require_liveness and packet.lighting_status == KioskLightingStatus.NORMAL:
            yaw = LivenessChallenge._compute_yaw_ratio(face.detected_face.landmarks)
            if yaw is not None and abs(yaw) < LivenessChallenge.CENTER_YAW:
                score = face.real_score
        return self._suspicion.observe(
            now=packet.timestamp,
            employee_id=employee_id,
            full_name=face.full_name if face is not None else self._name_of_locked(employee_id),
            failed=live.phase == LivenessPhase.TIMED_OUT,
            spoof=live.phase == LivenessPhase.SPOOF_SUSPECTED,
            real_score=score,
            unknown=any(f.is_in_priority_zone and f.status == KioskFaceStatus.UNKNOWN for f in packet.faces),
        )

    def _name_of_locked(self, employee_id: Optional[str]) -> Optional[str]:
        face = self.session.selected_face
        return face.full_name if face is not None and face.employee_id == employee_id else None

    def _step_auto_locked(self, face: Any, grace_holding: bool, ts: float) -> Optional[str]:
        """Trả về mã nhân viên cần tự chấm công ngay, hoặc None. Mỗi lượt đứng trước camera chỉ ghi một lần."""
        current = face.employee_id if face is not None else None
        if self._recorded_id is not None:
            if current == self._recorded_id or (current is None and grace_holding):
                self._recorded_seen_at = ts
            elif current is not None or ts - self._recorded_seen_at >= _AUTO_REARM_SEC:
                self._recorded_id = None
        if current is None:
            return None
        if current == self._recorded_id:
            if not self._is_submitting and self.session.state != SessionState.PENDING_CONFIRM:
                # Đã ghi xong: không bắt quay đầu lại khi người đó còn đứng trước camera
                self.session.set_liveness_passed(None)
                self.recognition_worker.reset_liveness()
                self._latest_liveness = LivenessSnapshot(
                    phase=LivenessPhase.INACTIVE,
                    employee_id=current,
                    timeout_sec=self._liveness_timeout_sec,
                )
            return None
        ready = (
            self.session.state == SessionState.TRACKING
            and not self._is_submitting
            and (not self._require_liveness or self.session.liveness_passed_employee_id == current)
        )
        if not ready:
            return None
        self._recorded_id = current
        self._recorded_seen_at = ts
        return current

    def _auto_record(self, employee_id: str, now: float) -> None:
        """Tự chọn vào/ra rồi đi qua đúng đường xác nhận sẵn có (kiểm tra lại danh tính, vị trí, độ tươi)."""
        res = self.attendance.next_action(employee_id)
        started = (
            res.ok
            and self.request_attendance_intent(res.data, now=now)
            and self.confirm_attendance_async()
        )
        if started:
            return
        feedback = None
        with self._lock:
            self._recorded_id = None
            if not res.ok:
                self._feedback = feedback = AttendanceFeedback(
                    status=AttendanceFeedbackStatus.ERROR,
                    employee_id=employee_id,
                    error_code=res.error_code,
                    message=res.message,
                    created_at=now,
                )
        logger.warning(f"Chưa tự chấm công được cho {employee_id}: {res.message}")
        if feedback is not None:
            self.signals.attendance_completed.emit(feedback)

    def _cancel_pending_locked(self, reason: CancelReason, now: float) -> None:
        self.session.cancel()
        self._pending_confirmation = None
        self._recorded_id = None
        self._feedback = AttendanceFeedback(
            status=AttendanceFeedbackStatus.CANCELLED,
            cancel_reason=reason,
            created_at=now,
        )

    def _emit_cancellation(
        self,
        reason: CancelReason,
        feedback: Optional[AttendanceFeedback],
    ) -> None:
        try:
            self.signals.confirmation_cancelled.emit(reason)
        except Exception as exc:
            logger.warning(f"KioskController confirmation_cancelled emit error: {exc}")
        if feedback is not None:
            try:
                self.signals.attendance_completed.emit(feedback)
            except Exception as exc:
                logger.warning(f"KioskController attendance_completed emit error: {exc}")

    # ------------------------------------------------------------------
    # Intent-Based Attendance Actions
    # ------------------------------------------------------------------

    def request_attendance_intent(
        self,
        action: Union[AttendanceAction, str],
        now: Optional[float] = None,
    ) -> bool:
        """Transition TRACKING -> PENDING_CONFIRM for explicit CHECK_IN / CHECK_OUT user intent."""
        action_enum = _coerce_action(action)
        if action_enum is None:
            return False

        cur_time = now if now is not None else time.time()
        pending_to_emit: Optional[PendingConfirmation] = None

        with self._lock:
            if self._is_submitting or self._backend_error is not None:
                return False
            if self.session.state != SessionState.TRACKING:
                return False
            selected = self.session.selected_face
            if (
                selected is None
                or selected.status != RecognitionStatus.RECOGNIZED
                or not selected.employee_id
            ):
                return False
            effective_stale = self._effective_max_stale_sec_locked()
            if (
                self.session.last_result_time is None
                or (cur_time - self.session.last_result_time) > effective_stale
            ):
                return False
            if self._lighting_status == KioskLightingStatus.TOO_DARK:
                return False

            if self._require_liveness:
                liveness_valid = (
                    self.session.liveness_passed_employee_id == selected.employee_id
                    and self.session.liveness_passed_bbox is not None
                    and bbox_iou(self.session.liveness_passed_bbox, selected.detected_face.bbox)
                    >= self.session.min_iou
                )
                if not liveness_valid:
                    return False

            if not self.session.request_intent(action_enum.value):
                return False

            pending_to_emit = PendingConfirmation(
                employee_id=selected.employee_id,
                full_name=selected.full_name or "",
                action=action_enum,
                similarity=float(selected.similarity),
                requested_at=cur_time,
            )
            self._pending_confirmation = pending_to_emit
            ui_state = self._build_ui_state_locked()

        try:
            self.signals.confirmation_required.emit(pending_to_emit)
        except Exception as exc:
            logger.warning(f"KioskController confirmation_required emit error: {exc}")
        self._emit_state(ui_state)
        return True

    def cancel_pending_confirmation(
        self,
        reason: CancelReason = CancelReason.USER_CANCELLED,
        now: Optional[float] = None,
    ) -> bool:
        """Cancel an active pending confirmation without recording attendance."""
        cur_time = now if now is not None else time.time()
        with self._lock:
            if self.session.state != SessionState.PENDING_CONFIRM and self._pending_confirmation is None:
                return False
            self._cancel_pending_locked(reason, cur_time)
            feedback = self._feedback
            ui_state = self._build_ui_state_locked()

        self._emit_cancellation(reason, feedback)
        self._emit_state(ui_state)
        return True

    def confirm_attendance(
        self,
        now: Optional[float] = None,
    ) -> ServiceResult[Dict[str, Any]]:
        """Revalidate identity, bbox continuity, liveness, and freshness, then record via AttendanceService."""
        cur_time = now if now is not None else time.time()
        cancelled_reason: Optional[CancelReason] = None

        with self._lock:
            if (
                self.session.state != SessionState.PENDING_CONFIRM
                or self._pending_confirmation is None
                or self._is_submitting
            ):
                return ServiceResult.failure(
                    "INVALID_STATE",
                    "No pending attendance confirmation to commit.",
                )

            pending = self._pending_confirmation
            selected = self.session.selected_face

            if (
                selected is None
                or selected.status != RecognitionStatus.RECOGNIZED
                or not selected.employee_id
            ):
                cancelled_reason = CancelReason.FACE_LOST
            elif selected.employee_id != pending.employee_id:
                cancelled_reason = CancelReason.IDENTITY_CHANGED
            elif (
                self.session.pending_bbox is None
                or bbox_iou(self.session.pending_bbox, selected.detected_face.bbox) < self.session.min_iou
            ):
                cancelled_reason = CancelReason.BBOX_DISCONTINUITY
            elif self._require_liveness and not (
                self.session.liveness_passed_employee_id == pending.employee_id
                and self.session.liveness_passed_bbox is not None
                and bbox_iou(self.session.liveness_passed_bbox, selected.detected_face.bbox)
                >= self.session.min_iou
            ):
                cancelled_reason = CancelReason.LIVENESS_LOST
            elif (
                self.session.last_result_time is None
                or (cur_time - self.session.last_result_time) > self._effective_max_stale_sec_locked()
            ):
                cancelled_reason = CancelReason.STALE_RESULT

            if cancelled_reason is not None:
                self._cancel_pending_locked(cancelled_reason, cur_time)
                cancel_feedback = self._feedback
                cancel_ui_state = self._build_ui_state_locked()
            else:
                cancel_feedback = None
                cancel_ui_state = None

                # Atomically clear pending confirmation before calling AttendanceService to block duplicates
                action_enum = pending.action
                emp_id = pending.employee_id
                full_name = pending.full_name
                verified_face = selected
                self.session.cancel()
                self._pending_confirmation = None
                self._is_submitting = True
                submitting_state = self._build_ui_state_locked()

        if cancelled_reason is not None:
            self._emit_cancellation(cancelled_reason, cancel_feedback)
            if cancel_ui_state is not None:
                self._emit_state(cancel_ui_state)
            return ServiceResult.failure(
                cancelled_reason.value.upper(),
                "Pending attendance confirmation was cancelled due to failed revalidation.",
            )

        self._emit_state(submitting_state)

        try:
            if action_enum == AttendanceAction.CHECK_IN:
                res = self.attendance.check_in(
                    employee_id=emp_id,
                    full_name=full_name,
                    verified_recognition=verified_face,
                )
            else:
                res = self.attendance.check_out(
                    employee_id=emp_id,
                    full_name=full_name,
                    verified_recognition=verified_face,
                )
        except Exception as exc:
            logger.exception(f"AttendanceService failed during confirm_attendance for emp={emp_id}: {exc}")
            res = ServiceResult.failure("DATABASE_ERROR", f"Database error: {exc}")

        with self._lock:
            self._is_submitting = False
            data = res.data if isinstance(res.data, dict) else {}
            if res.ok:
                self._suspicion.clear(emp_id)
                time_val = (
                    data.get("check_in_vn")
                    if action_enum == AttendanceAction.CHECK_IN
                    else data.get("check_out_vn")
                ) or ""
                date_val = data.get("date") or ""
                timestamp_str = f"{date_val} {time_val}".strip()
                feedback = AttendanceFeedback(
                    status=AttendanceFeedbackStatus.SUCCESS,
                    action=action_enum,
                    employee_id=emp_id,
                    full_name=full_name,
                    timestamp_str=timestamp_str,
                    work_duration=str(data.get("work_duration") or ""),
                    error_code=None,
                    message=res.message,
                    cancel_reason=CancelReason.NONE,
                    created_at=cur_time,
                )
                # Require fresh liveness for the next attendance action
                self.session.set_liveness_passed(None)
                self.recognition_worker.reset_liveness()
                self._latest_liveness = LivenessSnapshot(
                    phase=LivenessPhase.INACTIVE,
                    timeout_sec=self._liveness_timeout_sec,
                )
            else:
                fb_status = (
                    AttendanceFeedbackStatus.ERROR
                    if res.error_code == "DATABASE_ERROR"
                    else AttendanceFeedbackStatus.REJECTED
                )
                feedback = AttendanceFeedback(
                    status=fb_status,
                    action=action_enum,
                    employee_id=emp_id,
                    full_name=full_name,
                    error_code=res.error_code,
                    message=res.message,
                    cancel_reason=CancelReason.NONE,
                    created_at=cur_time,
                )
            if feedback.status == AttendanceFeedbackStatus.ERROR:
                self._recorded_id = None  # lỗi ghi: cho phép thử lại
            self._feedback = feedback
            ui_state = self._build_ui_state_locked()

        try:
            self.signals.attendance_completed.emit(feedback)
        except Exception as exc:
            logger.warning(f"KioskController attendance_completed emit error: {exc}")
        self._emit_state(ui_state)
        return res

    def confirm_attendance_async(self) -> bool:
        """Dispatch `confirm_attendance()` on a short-lived background thread to keep UI non-blocking."""
        with self._lock:
            if (
                self.session.state != SessionState.PENDING_CONFIRM
                or self._pending_confirmation is None
                or self._is_submitting
            ):
                return False
            if self._submit_thread is not None and self._submit_thread.is_alive():
                return False

            def _task() -> None:
                self.confirm_attendance()

            t = threading.Thread(target=_task, daemon=True, name="KioskAttendanceSubmit")
            self._submit_thread = t
            t.start()
            return True

    def clear_feedback(self) -> None:
        """Clear transient attendance feedback banner."""
        with self._lock:
            self._feedback = AttendanceFeedback()
            ui_state = self._build_ui_state_locked()
        self._emit_state(ui_state)

    # ------------------------------------------------------------------
    # Backward-Compatible Phase 0/1 Helpers
    # ------------------------------------------------------------------

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        captured_at: Optional[float] = None,
    ) -> ServiceResult[FrameResult]:
        return self.recognition.recognize_frame(frame_bgr, captured_at=captured_at)

    def submit_verified_attendance(
        self,
        action_mode: str = "auto",
    ) -> ServiceResult[Dict[str, Any]]:
        selected = self.session.selected_face
        if selected is None or selected.status != RecognitionStatus.RECOGNIZED or not selected.employee_id:
            return ServiceResult.failure(
                "NO_VALID_RECOGNITION",
                "No valid recognized employee selected for attendance.",
            )
        return self.attendance.record_attendance(
            employee_id=selected.employee_id,
            full_name=selected.full_name or "",
            action_mode=action_mode,
            verified_recognition=selected,
        )

    def reset_session(self) -> None:
        with self._lock:
            self.recognition_worker.reset_tracking()
            self._suspicion.reset()
            self.session.set_liveness_passed(None)
            self.session.cancel()
            self.session.selected_face = None
            self.session.last_result_time = None
            self.session.state = SessionState.IDLE
            self._latest_faces = []
            self._latest_priority_zone = None
            self._latest_lighting = ""
            self._latest_liveness = LivenessSnapshot(
                phase=LivenessPhase.INACTIVE,
                timeout_sec=self._liveness_timeout_sec,
            )
            self._pending_confirmation = None
            self._recorded_id = None
            self._feedback = AttendanceFeedback()
            self._lighting_status = KioskLightingStatus.NORMAL
            self._ambient_luma = None
            self._roi_luma = None
            self._blur_score = None
            self._capture_fps = 0.0
            self._avg_frame_interval = 0.0
            self._low_fps_streak = 0
            self._is_submitting = False
            ui_state = self._build_ui_state_locked()
        self._emit_state(ui_state)
