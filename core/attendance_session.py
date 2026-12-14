"""
OLPAI v1.5.1 — Priority Zone Selector & Intent-Based Attendance State Machine.

Đảm bảo:
  - Chỉ chọn 1 khuôn mặt ưu tiên có tâm nằm trong Priority Zone (40% x 55% giữa khung hình).
  - Áp dụng grace_frames nhất quán khi khuôn mặt đang chọn tạm thời biến mất.
  - Kiểm tra liên tục cả employee_id lẫn vị trí bounding box (IoU) và độ tươi (freshness).
  - Không bao giờ tự động chấm công; chỉ ghi nhận khi có ý định + xác nhận tường minh.
"""

import time
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from core.attendance_db import AttendanceDB
from core.pipeline import RecognitionResult


class SessionState(str, Enum):
    IDLE = "IDLE"
    TRACKING = "TRACKING"
    PENDING_CONFIRM = "PENDING_CONFIRM"


def get_priority_zone_rect(frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
    """Trả về (x1, y1, x2, y2) của Priority Zone cố định ở giữa khung hình (40% x 55%)."""
    zw = int(frame_w * 0.40)
    zh = int(frame_h * 0.55)
    x1 = (frame_w - zw) // 2
    y1 = (frame_h - zh) // 2
    return x1, y1, x1 + zw, y1 + zh


def _bbox_area(bbox) -> float:
    return max(0.0, float(bbox[2] - bbox[0])) * max(0.0, float(bbox[3] - bbox[1]))


def _bbox_iou(b1, b2) -> float:
    x1 = max(float(b1[0]), float(b2[0]))
    y1 = max(float(b1[1]), float(b2[1]))
    x2 = min(float(b1[2]), float(b2[2]))
    y2 = min(float(b1[3]), float(b2[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = _bbox_area(b1) + _bbox_area(b2) - inter
    return inter / union if union > 0.0 else 0.0


def _is_center_in_zone(bbox, zone: Tuple[int, int, int, int]) -> bool:
    cx = (float(bbox[0]) + float(bbox[2])) / 2.0
    cy = (float(bbox[1]) + float(bbox[3])) / 2.0
    zx1, zy1, zx2, zy2 = zone
    return zx1 <= cx <= zx2 and zy1 <= cy <= zy2


class PriorityZoneSelector:
    """Chọn khuôn mặt ưu tiên trong Priority Zone với grace_frames và hysteresis."""

    def __init__(self, grace_frames: int = 3, switch_frames: int = 3, area_ratio: float = 1.25):
        self.grace_frames = grace_frames
        self.switch_frames = switch_frames
        self.area_ratio = area_ratio

        self.selected_id: Optional[str] = None
        self._missing_count: int = 0
        self._candidate_id: Optional[str] = None
        self._candidate_count: int = 0

    def reset(self) -> None:
        self.selected_id = None
        self._missing_count = 0
        self._candidate_id = None
        self._candidate_count = 0

    def select(
        self,
        results: List[RecognitionResult],
        frame_w: int,
        frame_h: int,
    ) -> Optional[RecognitionResult]:
        zone = get_priority_zone_rect(frame_w, frame_h)
        in_zone = [
            r for r in results
            if r.is_recognized and r.employee_id and _is_center_in_zone(r.detected_face.bbox, zone)
        ]

        if not in_zone:
            self._candidate_id = None
            self._candidate_count = 0
            if self.selected_id is not None:
                self._missing_count += 1
                if self._missing_count > self.grace_frames:
                    self.selected_id = None
            return None

        largest = max(in_zone, key=lambda r: _bbox_area(r.detected_face.bbox))

        if self.selected_id is None:
            self._missing_count = 0
            self.selected_id = largest.employee_id
            return largest

        matches = [r for r in in_zone if r.employee_id == self.selected_id]
        if not matches:
            # Áp dụng grace_frames nhất quán ngay cả khi có mặt khác trong vùng
            self._missing_count += 1
            if self._missing_count <= self.grace_frames:
                return None
            self.selected_id = largest.employee_id
            self._missing_count = 0
            self._candidate_id = None
            self._candidate_count = 0
            return largest

        self._missing_count = 0
        current_match = max(matches, key=lambda r: _bbox_area(r.detected_face.bbox))

        # Hysteresis: chỉ đổi sang mặt khác nếu lớn hơn đáng kể trong nhiều frame liên tiếp
        cur_area = _bbox_area(current_match.detected_face.bbox)
        best_area = _bbox_area(largest.detected_face.bbox)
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
                return largest
        else:
            self._candidate_id = None
            self._candidate_count = 0

        return current_match


class IntentAttendanceSession:
    """State machine chấm công theo ý định người dùng (IDLE -> TRACKING -> PENDING_CONFIRM)."""

    def __init__(self, max_stale_sec: float = 1.5, min_iou: float = 0.25, require_liveness: bool = False):
        self.max_stale_sec = max_stale_sec
        self.min_iou = min_iou
        self.require_liveness = require_liveness

        self.state: SessionState = SessionState.IDLE
        self.selected_face: Optional[RecognitionResult] = None
        self.last_result_time: Optional[float] = None
        self.liveness_passed_employee_id: Optional[str] = None
        self.liveness_passed_bbox = None
        self.pending_action: Optional[str] = None
        self.pending_employee_id: Optional[str] = None
        self.pending_full_name: Optional[str] = None
        self.pending_bbox = None
        self.status_message: str = "Đưa khuôn mặt vào vùng ưu tiên"

    def set_liveness_passed(self, employee_id: Optional[str], bbox=None) -> None:
        self.liveness_passed_employee_id = employee_id
        self.liveness_passed_bbox = bbox if employee_id is not None else None

    def _clear_pending(self) -> None:
        self.pending_action = None
        self.pending_employee_id = None
        self.pending_full_name = None
        self.pending_bbox = None

    def update_tracking(
        self,
        selected_face: Optional[RecognitionResult],
        result_timestamp: Optional[float] = None,
    ) -> None:
        self.selected_face = selected_face
        if selected_face is not None:
            self.last_result_time = result_timestamp if result_timestamp is not None else time.time()

        # Kiểm tra liên tục cho liveness_passed (cả employee_id lẫn bbox IoU)
        if self.liveness_passed_employee_id is not None:
            liveness_ok = (
                selected_face is not None
                and selected_face.employee_id == self.liveness_passed_employee_id
                and self.liveness_passed_bbox is not None
                and _bbox_iou(self.liveness_passed_bbox, selected_face.detected_face.bbox) >= self.min_iou
            )
            if not liveness_ok:
                self.liveness_passed_employee_id = None
                self.liveness_passed_bbox = None
            else:
                self.liveness_passed_bbox = selected_face.detected_face.bbox

        if self.state == SessionState.PENDING_CONFIRM:
            same_id = selected_face is not None and selected_face.employee_id == self.pending_employee_id
            continuous_box = (
                same_id
                and self.pending_bbox is not None
                and _bbox_iou(self.pending_bbox, selected_face.detected_face.bbox) >= self.min_iou
            )
            if not continuous_box:
                self._clear_pending()
                self.state = SessionState.TRACKING if selected_face is not None else SessionState.IDLE
                self.status_message = "Đã hủy xác nhận do mất mặt hoặc đổi vị trí/danh tính"
            else:
                self.pending_bbox = selected_face.detected_face.bbox
            return

        if selected_face is not None:
            self.state = SessionState.TRACKING
            self.status_message = f"Đã chọn: {selected_face.full_name} | [1/I] Vào  [2/O] Ra"
        else:
            self.state = SessionState.IDLE
            self.status_message = "Đưa khuôn mặt vào vùng ưu tiên"

    def request_intent(self, action: str) -> bool:
        if action not in ("check_in", "check_out"):
            return False
        if self.state != SessionState.TRACKING or self.selected_face is None:
            return False
        if self.require_liveness and self.liveness_passed_employee_id != self.selected_face.employee_id:
            return False

        self.state = SessionState.PENDING_CONFIRM
        self.pending_action = action
        self.pending_employee_id = self.selected_face.employee_id
        self.pending_full_name = self.selected_face.full_name
        self.pending_bbox = self.selected_face.detected_face.bbox
        label = "CHECK_IN" if action == "check_in" else "CHECK_OUT"
        self.status_message = f"Xác nhận {label} cho {self.pending_full_name}? [Y/Enter: Đồng ý | N/ESC: Hủy]"
        return True

    def cancel(self) -> None:
        self._clear_pending()
        self.state = SessionState.TRACKING if self.selected_face is not None else SessionState.IDLE
        self.status_message = "Đã hủy thao tác"

    def confirm(self, db: AttendanceDB, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        if self.state != SessionState.PENDING_CONFIRM:
            return None
        if self.selected_face is None or self.selected_face.employee_id != self.pending_employee_id:
            self.cancel()
            return None
        if self.require_liveness:
            liveness_valid = (
                self.liveness_passed_employee_id == self.pending_employee_id
                and self.liveness_passed_bbox is not None
                and _bbox_iou(self.liveness_passed_bbox, self.selected_face.detected_face.bbox) >= self.min_iou
            )
            if not liveness_valid:
                self.cancel()
                self.status_message = "Chưa hoàn thành xác thực người thật"
                return {"action": "rejected", "message": self.status_message}

        cur_time = now if now is not None else time.time()
        if self.last_result_time is None or (cur_time - self.last_result_time) > self.max_stale_sec:
            self.cancel()
            self.status_message = "Dữ liệu nhận diện đã cũ, vui lòng thử lại"
            return {"action": "rejected", "message": self.status_message}

        action = self.pending_action
        emp_id = self.pending_employee_id
        full_name = self.pending_full_name or ""

        # Reset trạng thái ngay để chống gửi trùng lặp
        self._clear_pending()
        self.state = SessionState.TRACKING

        try:
            if action == "check_in":
                res = db.check_in(emp_id, full_name)
            elif action == "check_out":
                res = db.check_out(emp_id, full_name)
            else:
                return None
        except Exception:
            self.status_message = "Lỗi cơ sở dữ liệu khi chấm công"
            return {"action": "error", "message": self.status_message}

        self.status_message = res.get("message", "")
        return res
