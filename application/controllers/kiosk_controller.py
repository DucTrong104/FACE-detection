"""Attendance Kiosk controller sharing the single ResourceContainer."""

from typing import Any, Dict, Optional

import numpy as np

from application.resources.resource_container import ResourceContainer
from application.services.attendance_service import AttendanceService
from application.services.models import ServiceResult
from application.services.recognition_service import RecognitionService
from application.services.system_service import SystemService
from core.attendance_session import IntentAttendanceSession, PriorityZoneSelector
from core.liveness import LivenessChallenge
from core.pipeline import FrameResult, RecognitionStatus


class KioskController:
    """Controller cho màn hình Attendance Kiosk (nhận diện, liveness và chấm công)."""

    def __init__(self, resources: ResourceContainer, require_liveness: bool = True):
        self.resources = resources
        self.system = SystemService(resources)
        self.recognition = RecognitionService(resources)
        self.attendance = AttendanceService(resources)

        self.selector = PriorityZoneSelector()
        self.session = IntentAttendanceSession(require_liveness=require_liveness)
        self.liveness = LivenessChallenge(timeout_sec=8.0)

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
                "Chưa có nhân viên được nhận diện hợp lệ để chấm công.",
            )
        return self.attendance.record_attendance(
            employee_id=selected.employee_id,
            full_name=selected.full_name or "",
            action_mode=action_mode,
            verified_recognition=selected,
        )

    def reset_session(self) -> None:
        self.liveness.reset()
        self.session.set_liveness_passed(None)
        self.session.cancel()
        self.selector.reset()
