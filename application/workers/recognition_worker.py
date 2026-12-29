"""Asynchronous face recognition worker with Priority Zone selection, liveness, and fault isolation."""

import threading
import time
from typing import Any, Callable, List, Optional, Tuple

from loguru import logger

from application.services.models import ServiceResult
from application.services.recognition_service import RecognitionService
from application.workers.kiosk_models import (
    PRIORITY_ZONE_HEIGHT_RATIO,
    PRIORITY_ZONE_WIDTH_RATIO,
    KioskFaceItem,
    KioskFaceStatus,
    KioskLightingStatus,
    LivenessChallengeKind,
    LivenessPhase,
    LivenessSnapshot,
    PriorityZoneState,
    RecognitionPacket,
    WorkerErrorCode,
    WorkerErrorEvent,
    bbox_area,
    bbox_iou,
    compute_priority_zone_rect,
    is_bbox_center_in_zone,
    mirror_bbox,
    normalize_bbox,
)
from application.workers.kiosk_signals import KioskSignals
from core.face_quality import LightingMonitor
from core.liveness import ChallengeType, LivenessChallenge
from core.low_light import LightingCondition
from core.pipeline import FrameResult, RecognitionResult, RecognitionStatus

_STATUS_MAP = {
    RecognitionStatus.RECOGNIZED: KioskFaceStatus.RECOGNIZED,
    RecognitionStatus.UNKNOWN: KioskFaceStatus.UNKNOWN,
    RecognitionStatus.LOW_QUALITY: KioskFaceStatus.LOW_QUALITY,
    RecognitionStatus.AMBIGUOUS: KioskFaceStatus.AMBIGUOUS,
    RecognitionStatus.QDRANT_UNAVAILABLE: KioskFaceStatus.QDRANT_UNAVAILABLE,
    RecognitionStatus.METADATA_UNAVAILABLE: KioskFaceStatus.METADATA_UNAVAILABLE,
    RecognitionStatus.GENERATION_INCONSISTENT: KioskFaceStatus.GENERATION_INCONSISTENT,
    RecognitionStatus.ERROR: KioskFaceStatus.ERROR,
}

# Trạng thái có thể gặp khi đúng người đó đang quay nghiêng
_TRACKABLE_STATUSES = (
    RecognitionStatus.UNKNOWN,
    RecognitionStatus.LOW_QUALITY,
    RecognitionStatus.AMBIGUOUS,
)

_INFRA_STATUS_TO_ERROR = {
    RecognitionStatus.QDRANT_UNAVAILABLE: WorkerErrorCode.QDRANT_UNAVAILABLE,
    RecognitionStatus.METADATA_UNAVAILABLE: WorkerErrorCode.METADATA_UNAVAILABLE,
    RecognitionStatus.GENERATION_INCONSISTENT: WorkerErrorCode.GENERATION_INCONSISTENT,
    RecognitionStatus.ERROR: WorkerErrorCode.RECOGNITION_ERROR,
}

_SERVICE_ERROR_CODE_MAP = {
    "QDRANT_UNAVAILABLE": WorkerErrorCode.QDRANT_UNAVAILABLE,
    "METADATA_UNAVAILABLE": WorkerErrorCode.METADATA_UNAVAILABLE,
    "GENERATION_INCONSISTENT": WorkerErrorCode.GENERATION_INCONSISTENT,
    "RECOGNITION_ERROR": WorkerErrorCode.RECOGNITION_ERROR,
    "INVALID_FRAME": WorkerErrorCode.RECOGNITION_ERROR,
}

_CHALLENGE_MAP = {
    ChallengeType.TURN_LEFT: LivenessChallengeKind.TURN_LEFT,
    ChallengeType.TURN_RIGHT: LivenessChallengeKind.TURN_RIGHT,
    ChallengeType.MOVE_CLOSER: LivenessChallengeKind.MOVE_CLOSER,
}

_LIGHTING_MAP = {
    LightingCondition.NORMAL: KioskLightingStatus.NORMAL,
    LightingCondition.LOW_LIGHT: KioskLightingStatus.LOW_LIGHT,
    LightingCondition.TOO_DARK: KioskLightingStatus.TOO_DARK,
    LightingCondition.BLURRY: KioskLightingStatus.BLURRY,
    LightingCondition.GLARE: KioskLightingStatus.GLARE,
}


def _to_kiosk_lighting(value: Any) -> KioskLightingStatus:
    if isinstance(value, KioskLightingStatus):
        return value
    if isinstance(value, LightingCondition):
        return _LIGHTING_MAP.get(value, KioskLightingStatus.NORMAL)
    if isinstance(value, str):
        norm = value.strip().lower()
        for item in KioskLightingStatus:
            if item.value == norm:
                return item
    return KioskLightingStatus.NORMAL


def _map_service_error_code(
    service_result: ServiceResult[FrameResult],
    frame_result: Optional[FrameResult],
) -> WorkerErrorCode:
    if service_result.ok:
        return WorkerErrorCode.NONE
    if service_result.error_code:
        mapped = _SERVICE_ERROR_CODE_MAP.get(service_result.error_code.upper())
        if mapped is not None:
            return mapped
    if frame_result is not None:
        for r in frame_result.results:
            if r.status in (
                RecognitionStatus.QDRANT_UNAVAILABLE,
                RecognitionStatus.METADATA_UNAVAILABLE,
                RecognitionStatus.GENERATION_INCONSISTENT,
            ):
                return _INFRA_STATUS_TO_ERROR[r.status]
    return WorkerErrorCode.RECOGNITION_ERROR


class KioskPriorityZoneSelector:
    """Priority Zone selector (40% width x 55% height centered rectangle) with hysteresis & grace frames.

    A recognized face is eligible only when its bounding-box center falls inside the
    centered 40% x 55% Priority Zone. Among eligible faces, prioritizes the largest
    bounding-box area with consecutive-frame hysteresis (`switch_frames`, `area_ratio`)
    and transient disappearance tolerance (`grace_frames`).
    """

    def __init__(
        self,
        width_ratio: float = PRIORITY_ZONE_WIDTH_RATIO,
        height_ratio: float = PRIORITY_ZONE_HEIGHT_RATIO,
        grace_frames: int = 3,
        switch_frames: int = 3,
        area_ratio: float = 1.25,
        max_track_sec: float = 5.0,
    ):
        self.width_ratio = float(width_ratio)
        self.height_ratio = float(height_ratio)
        self.grace_frames = max(0, int(grace_frames))
        self.switch_frames = max(1, int(switch_frames))
        self.area_ratio = float(area_ratio)
        self.max_track_sec = float(max_track_sec)
        self.tracked_face: Optional[RecognitionResult] = None
        self._last_bbox: Any = None
        self._last_seen_at: float = 0.0

        self.selected_id: Optional[str] = None
        self._missing_count: int = 0
        self._candidate_id: Optional[str] = None
        self._candidate_count: int = 0

    def reset(self) -> None:
        self.selected_id = None
        self.tracked_face = None
        self._last_bbox = None
        self._missing_count = 0
        self._candidate_id = None
        self._candidate_count = 0

    def _find_tracked(
        self,
        results: List[RecognitionResult],
        now: float,
        low_light: bool = False,
    ) -> Optional[RecognitionResult]:
        """Khuôn mặt vẫn ở đúng chỗ cũ nhưng quay nghiêng nên tạm thời không nhận ra danh tính."""
        if self.selected_id is None or self._last_bbox is None or now - self._last_seen_at > self.max_track_sec:
            return None
        min_track_iou = 0.28 if low_light else 0.4
        best = max(results, key=lambda r: bbox_iou(self._last_bbox, r.detected_face.bbox), default=None)
        if (
            best is None
            or best.status not in _TRACKABLE_STATUSES
            or bbox_iou(self._last_bbox, best.detected_face.bbox) < min_track_iou
        ):
            return None
        return best

    def select(
        self,
        results: List[RecognitionResult],
        frame_w: int,
        frame_h: int,
        now: float = 0.0,
        track_turned_face: bool = False,
        low_light: bool = False,
    ) -> Tuple[Optional[RecognitionResult], PriorityZoneState]:
        zone = compute_priority_zone_rect(
            frame_w=frame_w,
            frame_h=frame_h,
            width_ratio=self.width_ratio,
            height_ratio=self.height_ratio,
        )
        self.tracked_face = None
        eligible: List[Tuple[RecognitionResult, float]] = [
            (r, bbox_area(r.detected_face.bbox))
            for r in results
            if r.status == RecognitionStatus.RECOGNIZED
            and bool(r.employee_id)
            and is_bbox_center_in_zone(r.detected_face.bbox, zone)
        ]

        if not eligible:
            self._candidate_id = None
            self._candidate_count = 0
            grace_holding = False
            tracked = self._find_tracked(results, now, low_light=low_light) if track_turned_face else None
            effective_grace = self.grace_frames + (2 if low_light else 0)
            if tracked is not None:
                self.tracked_face = tracked
                self._last_bbox = tracked.detected_face.bbox
                self._missing_count = 0
                grace_holding = True
            elif self.selected_id is not None:
                self._missing_count += 1
                if self._missing_count <= effective_grace:
                    grace_holding = True
                else:
                    self.selected_id = None
                    self._missing_count = 0
            return None, PriorityZoneState(
                zone=zone,
                selected_employee_id=self.selected_id if grace_holding else None,
                eligible_count=0,
                grace_holding=grace_holding,
                missing_frames=self._missing_count if grace_holding else 0,
                grace_frames=effective_grace,
            )

        largest, best_area = max(eligible, key=lambda item: item[1])

        if self.selected_id is None:
            self.selected_id = largest.employee_id
            self._missing_count = 0
            self._candidate_id = None
            self._candidate_count = 0
            return self._build_selected(largest, zone, len(eligible), now)

        matches = [(r, area) for r, area in eligible if r.employee_id == self.selected_id]
        if not matches:
            # Active candidate is no longer inside Priority Zone, while another eligible face IS inside.
            # Switch immediately so identity changes are never masked behind the departed employee.
            self.selected_id = largest.employee_id
            self._missing_count = 0
            self._candidate_id = None
            self._candidate_count = 0
            return self._build_selected(largest, zone, len(eligible), now)

        self._missing_count = 0
        current_match, cur_area = max(matches, key=lambda item: item[1])

        if largest.employee_id != self.selected_id and best_area > cur_area * self.area_ratio:
            if self._candidate_id == largest.employee_id:
                self._candidate_count += 1
            else:
                self._candidate_id = largest.employee_id
                self._candidate_count = 1
            if self._candidate_count >= self.switch_frames:
                self.selected_id = largest.employee_id
                self._candidate_id = None
                self._candidate_count = 0
                return self._build_selected(largest, zone, len(eligible), now)
        else:
            self._candidate_id = None
            self._candidate_count = 0

        return self._build_selected(current_match, zone, len(eligible), now)

    def _build_selected(
        self,
        chosen: RecognitionResult,
        zone,
        eligible_count: int,
        now: float,
    ) -> Tuple[RecognitionResult, PriorityZoneState]:
        self._last_bbox = chosen.detected_face.bbox
        self._last_seen_at = now
        raw_bbox = normalize_bbox(chosen.detected_face.bbox)
        disp_bbox = mirror_bbox(chosen.detected_face.bbox, zone.frame_w)
        return chosen, PriorityZoneState(
            zone=zone,
            selected_employee_id=chosen.employee_id,
            selected_full_name=chosen.full_name,
            selected_bbox=raw_bbox,
            selected_display_bbox=disp_bbox,
            eligible_count=eligible_count,
            grace_holding=False,
            missing_frames=0,
            grace_frames=self.grace_frames,
        )


class RecognitionWorker:
    """Process the latest unflipped BGR frame on a background thread without blocking UI.

    Consumes recognition solely through `RecognitionService` (backed by the shared
    `ResourceContainer`). Emits structured `RecognitionPacket` payloads (faces, Priority Zone
    state, Liveness Challenge-Response state, capture timestamp, and sequence number) via
    callbacks and/or Qt `KioskSignals`.
    """

    def __init__(
        self,
        recognition_service: RecognitionService,
        on_result: Optional[Callable[[ServiceResult, float, int], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        max_consecutive_errors: int = 10,
        on_packet: Optional[Callable[[RecognitionPacket], None]] = None,
        on_error_event: Optional[Callable[[WorkerErrorEvent], None]] = None,
        signals: Optional[KioskSignals] = None,
        selector: Optional[KioskPriorityZoneSelector] = None,
        liveness: Optional[LivenessChallenge] = None,
        liveness_timeout_sec: float = 8.0,
        enable_liveness: bool = True,
    ):
        self._svc = recognition_service
        self._on_result = on_result
        self._on_error = on_error
        self._max_consecutive_errors = max(1, int(max_consecutive_errors))
        self._on_packet = on_packet
        self._on_error_event = on_error_event
        self._signals = signals
        self._enable_liveness = bool(enable_liveness)
        self._liveness_timeout_sec = float(liveness_timeout_sec)

        self._selector = selector or KioskPriorityZoneSelector()
        self._liveness = liveness or LivenessChallenge(
            timeout_sec=self._liveness_timeout_sec,
            mirrored_input=False,
        )

        self._lighting = LightingMonitor()
        self._frame_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._new_frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._pending: Optional[Tuple[Any, float, Optional[int]]] = None
        self._seq: int = 0
        self._thread: Optional[threading.Thread] = None
        self._last_liveness_snapshot: LivenessSnapshot = LivenessSnapshot(
            phase=LivenessPhase.INACTIVE,
            timeout_sec=self._liveness_timeout_sec,
        )

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def selector(self) -> KioskPriorityZoneSelector:
        return self._selector

    @property
    def liveness(self) -> LivenessChallenge:
        return self._liveness

    def reset_tracking(self) -> None:
        """Reset Priority Zone selector and Liveness challenge state safely."""
        with self._state_lock:
            self._selector.reset()
            self._lighting.reset()
            self._liveness.reset()
            self._last_liveness_snapshot = LivenessSnapshot(
                phase=LivenessPhase.INACTIVE,
                timeout_sec=self._liveness_timeout_sec,
            )

    def reset_liveness(self) -> None:
        """Reset only Liveness challenge state (e.g., after bbox discontinuity or completed attendance)."""
        with self._state_lock:
            self._liveness.reset()
            self._last_liveness_snapshot = LivenessSnapshot(
                phase=LivenessPhase.INACTIVE,
                timeout_sec=self._liveness_timeout_sec,
            )

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._new_frame_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="RecognitionWorker")
        self._thread.start()

    def submit_frame(
        self,
        frame: Any,
        captured_at: Optional[float] = None,
        sequence_number: Optional[int] = None,
    ) -> None:
        ts = captured_at if captured_at is not None else time.time()
        frame_copy = frame.copy() if hasattr(frame, "copy") else frame
        with self._frame_lock:
            self._pending = (frame_copy, ts, sequence_number)
        self._new_frame_event.set()

    def evaluate_service_result(
        self,
        service_result: ServiceResult[FrameResult],
        frame_w: int,
        frame_h: int,
        captured_at: float,
        sequence_number: int,
        now: Optional[float] = None,
    ) -> RecognitionPacket:
        """Transform a RecognitionService result into a structured Kiosk RecognitionPacket."""
        frame_result: Optional[FrameResult] = service_result.data
        raw_results: List[RecognitionResult] = list(frame_result.results) if frame_result is not None else []
        frame_time_ms = float(frame_result.frame_time_ms) if frame_result is not None else 0.0
        error_code = _map_service_error_code(service_result, frame_result)
        error_detail = "" if error_code == WorkerErrorCode.NONE else (service_result.message or error_code.value)

        frame_lighting = _to_kiosk_lighting(
            getattr(frame_result, "lighting_condition", LightingCondition.NORMAL)
            if frame_result is not None
            else LightingCondition.NORMAL
        )
        ambient_luma = getattr(frame_result, "ambient_luma", None) if frame_result is not None else None
        frame_roi_luma = getattr(frame_result, "roi_luma", None) if frame_result is not None else None
        frame_blur = getattr(frame_result, "blur_score", None) if frame_result is not None else None
        low_light_enhanced = bool(getattr(frame_result, "low_light_enhanced", False)) if frame_result is not None else False
        is_low_light_frame = frame_lighting in (
            KioskLightingStatus.LOW_LIGHT,
            KioskLightingStatus.BLURRY,
        )

        with self._state_lock:
            eval_now = now if now is not None else captured_at
            selected_face, pz_state = self._selector.select(
                raw_results,
                frame_w,
                frame_h,
                now=eval_now,
                track_turned_face=self._enable_liveness and self._liveness.in_progress,
                low_light=is_low_light_frame,
            )
            active_face = selected_face if selected_face is not None else self._selector.tracked_face
            eff_lighting = (
                _to_kiosk_lighting(getattr(active_face, "lighting_condition", frame_lighting))
                if active_face is not None
                else frame_lighting
            )
            eff_roi_luma = (
                getattr(active_face, "roi_luma", None)
                if active_face is not None and getattr(active_face, "roi_luma", None) is not None
                else frame_roi_luma
            )
            eff_blur = (
                getattr(active_face, "blur_score", None)
                if active_face is not None and getattr(active_face, "blur_score", None) is not None
                else frame_blur
            )
            liveness_snapshot = self._evaluate_liveness_locked(
                selected_face=selected_face,
                grace_holding=pz_state.grace_holding,
                frame_h=frame_h,
                now=eval_now,
                tracked_face=self._selector.tracked_face,
                lighting_status=eff_lighting,
                roi_luma=eff_roi_luma,
                same_person_faces=sum(
                    r.status == RecognitionStatus.RECOGNIZED
                    and selected_face is not None
                    and r.employee_id == selected_face.employee_id
                    for r in raw_results
                ),
            )

            lighting = self._lighting.update(getattr(frame_result, "lighting", ""))

        zone = pz_state.zone
        face_items: List[KioskFaceItem] = []
        for r in raw_results:
            raw_bbox = normalize_bbox(r.detected_face.bbox)
            disp_bbox = mirror_bbox(r.detected_face.bbox, frame_w)
            in_zone = is_bbox_center_in_zone(r.detected_face.bbox, zone)
            face_status = _STATUS_MAP.get(r.status, KioskFaceStatus.ERROR)
            face_err_code = _INFRA_STATUS_TO_ERROR.get(r.status, WorkerErrorCode.NONE)
            face_items.append(
                KioskFaceItem(
                    bbox=raw_bbox,
                    display_bbox=disp_bbox,
                    status=face_status,
                    employee_id=r.employee_id if r.status == RecognitionStatus.RECOGNIZED else None,
                    full_name=r.full_name if r.status == RecognitionStatus.RECOGNIZED else None,
                    similarity=float(r.similarity) if r.status == RecognitionStatus.RECOGNIZED else 0.0,
                    is_in_priority_zone=in_zone,
                    is_selected=(selected_face is r),
                    error_code=face_err_code,
                    error_message=r.error_message,
                    processing_time_ms=float(r.processing_time_ms),
                )
            )

        return RecognitionPacket(
            timestamp=captured_at,
            sequence_number=sequence_number,
            frame_w=frame_w,
            frame_h=frame_h,
            frame_time_ms=frame_time_ms,
            faces=face_items,
            priority_zone=pz_state,
            liveness=liveness_snapshot,
            lighting_status=eff_lighting,
            ambient_luma=ambient_luma,
            roi_luma=eff_roi_luma,
            blur_score=eff_blur,
            low_light_enhanced=low_light_enhanced,
            error_code=error_code,
            error_detail=error_detail,
            raw_selected_face=selected_face,
            lighting=lighting,
        )

    def _evaluate_liveness_locked(
        self,
        selected_face: Optional[RecognitionResult],
        grace_holding: bool,
        frame_h: int,
        now: float,
        tracked_face: Optional[RecognitionResult] = None,
        lighting_status: KioskLightingStatus = KioskLightingStatus.NORMAL,
        roi_luma: Optional[float] = None,
        same_person_faces: int = 1,
    ) -> LivenessSnapshot:
        if not self._enable_liveness:
            return LivenessSnapshot(
                phase=LivenessPhase.PASSED if selected_face is not None else LivenessPhase.INACTIVE,
                challenge=None,
                employee_id=selected_face.employee_id if selected_face is not None else None,
                remaining_sec=0.0,
                timeout_sec=self._liveness_timeout_sec,
                passed=selected_face is not None,
                timed_out=False,
            )

        if grace_holding and tracked_face is None:
            # Preserve active challenge during brief transient detector drops within grace_frames.
            return self._last_liveness_snapshot

        face = selected_face if selected_face is not None else tracked_face
        employee_id = selected_face.employee_id if selected_face is not None else (
            self._selector.selected_id if tracked_face is not None else None
        )
        if face is None or not employee_id:
            self._liveness.reset()
            self._last_liveness_snapshot = LivenessSnapshot(
                phase=LivenessPhase.INACTIVE,
                challenge=None,
                employee_id=None,
                remaining_sec=0.0,
                timeout_sec=self._liveness_timeout_sec,
                passed=False,
                timed_out=False,
            )
            return self._last_liveness_snapshot

        if self._liveness.employee_id != employee_id:
            self._liveness.reset()

        if same_person_faces > 1 and self._liveness.guard:
            # Một người không thể có hai khuôn mặt cùng lúc: có ảnh hoặc màn hình trong khung hình
            liv_state = self._liveness.block_spoof(employee_id, now)
        else:
            liv_state = self._liveness.update(
                employee_id=employee_id,
                landmarks=face.detected_face.landmarks,
                bbox=face.detected_face.bbox,
                frame_h=frame_h,
                now=now,
                real_score=face.real_score,
                identity_confirmed=selected_face is not None,
                lighting_condition=lighting_status.value,
                roi_luma=roi_luma,
                spoof_reason=getattr(face, "spoof_device_label", None),
            )
        if liv_state is None:
            snap = LivenessSnapshot(
                phase=LivenessPhase.INACTIVE,
                challenge=None,
                employee_id=employee_id,
                remaining_sec=0.0,
                timeout_sec=self._liveness_timeout_sec,
                passed=False,
                timed_out=False,
            )
        else:
            if liv_state.too_dark:
                phase = LivenessPhase.TOO_DARK
            elif liv_state.passed:
                phase = LivenessPhase.PASSED
            elif liv_state.locked:
                phase = LivenessPhase.LOCKED
            elif liv_state.timed_out:
                phase = LivenessPhase.TIMED_OUT
            elif liv_state.spoof_suspected:
                phase = LivenessPhase.SPOOF_SUSPECTED
            elif self._liveness.waiting_for_center:
                phase = LivenessPhase.RETURN_CENTER
            else:
                phase = LivenessPhase.CHALLENGE_ACTIVE
            snap = LivenessSnapshot(
                phase=phase,
                challenge=_CHALLENGE_MAP.get(liv_state.challenge),
                employee_id=employee_id,
                remaining_sec=float(liv_state.remaining_sec),
                timeout_sec=self._liveness_timeout_sec,
                passed=liv_state.passed,
                timed_out=liv_state.timed_out,
                wrong_turn=liv_state.wrong_turn,
                too_dark=liv_state.too_dark,
                low_light=liv_state.low_light,
                too_close=liv_state.too_close,
                turn_progress=liv_state.turn_progress,
                completed=tuple(_CHALLENGE_MAP[c] for c in liv_state.completed),
                step=liv_state.step,
                total_steps=liv_state.total_steps,
            )
        self._last_liveness_snapshot = snap
        return snap

    def _emit_error(self, code: WorkerErrorCode, detail: str, ts: float) -> None:
        event = WorkerErrorEvent(code=code, detail=detail, recoverable=True, timestamp=ts)
        if self._on_error_event is not None:
            try:
                self._on_error_event(event)
            except Exception as exc:
                logger.warning(f"RecognitionWorker on_error_event callback failed: {exc}")
        if self._on_error is not None:
            try:
                self._on_error(detail)
            except Exception as exc:
                logger.warning(f"RecognitionWorker legacy on_error callback failed: {exc}")
        if self._signals is not None:
            try:
                self._signals.worker_error.emit(event)
            except Exception as exc:
                logger.warning(f"RecognitionWorker error signal emit failed: {exc}")

    def _emit_packet(self, packet: RecognitionPacket) -> None:
        if self._on_packet is not None:
            try:
                self._on_packet(packet)
            except Exception as exc:
                logger.warning(f"RecognitionWorker on_packet callback failed: {exc}")
        if self._signals is not None:
            try:
                self._signals.recognition_ready.emit(packet)
            except Exception as exc:
                logger.warning(f"RecognitionWorker recognition_ready signal emit failed: {exc}")

    def _run(self) -> None:
        consecutive_errors = 0
        while not self._stop_event.is_set():
            if not self._new_frame_event.wait(timeout=0.1):
                continue
            self._new_frame_event.clear()
            if self._stop_event.is_set():
                break

            with self._frame_lock:
                pending = self._pending
                self._pending = None
            if pending is None:
                continue

            frame, ts, incoming_seq = pending
            frame_h, frame_w = frame.shape[:2] if hasattr(frame, "shape") and len(frame.shape) >= 2 else (0, 0)

            try:
                res = self._svc.recognize_frame(frame, captured_at=ts)
                if incoming_seq is not None and incoming_seq > self._seq:
                    self._seq = incoming_seq
                else:
                    self._seq += 1
                seq = self._seq
                consecutive_errors = 0

                if self._on_result is not None:
                    self._on_result(res, ts, seq)

                packet = self.evaluate_service_result(
                    service_result=res,
                    frame_w=int(frame_w),
                    frame_h=int(frame_h),
                    captured_at=ts,
                    sequence_number=seq,
                )
                packet.frame = frame
                if packet.error_code != WorkerErrorCode.NONE:
                    self._emit_error(packet.error_code, packet.error_detail, ts)
                self._emit_packet(packet)
            except Exception as exc:
                consecutive_errors += 1
                logger.exception(
                    f"RecognitionWorker error ({consecutive_errors}/{self._max_consecutive_errors}): {exc}"
                )
                self._seq += 1
                seq = self._seq
                detail = str(exc)
                self._emit_error(WorkerErrorCode.RECOGNITION_ERROR, detail, ts)
                err_packet = RecognitionPacket(
                    timestamp=ts,
                    sequence_number=seq,
                    frame_w=int(frame_w),
                    frame_h=int(frame_h),
                    faces=[],
                    priority_zone=PriorityZoneState(
                        zone=compute_priority_zone_rect(int(frame_w), int(frame_h)),
                    ),
                    liveness=LivenessSnapshot(
                        phase=LivenessPhase.INACTIVE,
                        timeout_sec=self._liveness_timeout_sec,
                    ),
                    error_code=WorkerErrorCode.RECOGNITION_ERROR,
                    error_detail=detail,
                )
                self._emit_packet(err_packet)
                if consecutive_errors >= self._max_consecutive_errors:
                    break
                if self._stop_event.wait(0.1):
                    break

    def stop(self, timeout: float = 2.0) -> bool:
        self._stop_event.set()
        self._new_frame_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            alive = self._thread.is_alive()
            if not alive:
                self._thread = None
            return not alive
        return True
