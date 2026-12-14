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

from loguru import logger

from core.attendance_db import AttendanceDB
from core.pipeline import RecognitionResult


class SessionState(str, Enum):
    IDLE = "IDLE"
    TRACKING = "TRACKING"
    PENDING_CONFIRM = "PENDING_CONFIRM"


def get_priority_zone_rect(frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
    """Trả về (x1, y1, x2, y2) của Priority Zone cố định ở giữa khung hình (25% x 35%)."""
    zw = int(frame_w * 0.25)
    zh = int(frame_h * 0.35)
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
        t0 = time.perf_counter()
        zone = get_priority_zone_rect(frame_w, frame_h)
        eligible = [
            (r, _bbox_area(r.detected_face.bbox)) for r in results
            if r.is_recognized and r.employee_id
        ]

        if not eligible:
            self._candidate_id = None
            self._candidate_count = 0
            if self.selected_id is not None:
                self._missing_count += 1
                if self._missing_count > self.grace_frames:
                    self.selected_id = None
            logger.debug(
                f"PriorityZone select | eligible=0 | selected=None | dt={(time.perf_counter() - t0)*1000:.2f}ms"
            )
            return None

        in_zone = [(r, area) for r, area in eligible if _is_center_in_zone(r.detected_face.bbox, zone)]
        candidates = in_zone if in_zone else eligible
        largest, best_area = max(candidates, key=lambda item: item[1])

        if self.selected_id is None:
            self._missing_count = 0
            self.selected_id = largest.employee_id
            logger.debug(
                f"PriorityZone select | eligible={len(eligible)} | in_zone={len(in_zone)} "
                f"| immediate_selected={largest.employee_id} | dt={(time.perf_counter() - t0)*1000:.2f}ms"
            )
            return largest

        matches = [(r, area) for r, area in candidates if r.employee_id == self.selected_id]
        if not matches:
            # Có ứng viên hợp lệ khác (ví dụ có người vừa bước vào Priority Zone):
            # nếu người cũ không còn trong eligible hoặc có người trong vùng ưu tiên, chọn ngay ứng viên mới
            still_eligible = any(r.employee_id == self.selected_id for r, _ in eligible)
            if in_zone or not still_eligible:
                self.selected_id = largest.employee_id
                self._missing_count = 0
                self._candidate_id = None
                self._candidate_count = 0
                logger.debug(
                    f"PriorityZone switch | new={largest.employee_id} | in_zone={len(in_zone)} "
                    f"| dt={(time.perf_counter() - t0)*1000:.2f}ms"
                )
                return largest

            self._missing_count += 1
            if self._missing_count <= self.grace_frames:
                return None
            self.selected_id = largest.employee_id
            self._missing_count = 0
            self._candidate_id = None
            self._candidate_count = 0
            return largest

        self._missing_count = 0
        current_match, cur_area = max(matches, key=lambda item: item[1])

        # Hysteresis: chỉ đổi sang mặt khác nếu lớn hơn đáng kể trong nhiều frame liên tiếp
        if largest.employee_id != self.selected_id and best_area > cur_area * self.area_ratio:
            if self._candidate_id == largest.employee_id:
                self._candidate_count += 1
            else:
                self._candidate_id = largest.employee_id
                self._candidate_count = 1

            logger.debug(
                f"PriorityZone hysteresis | cur={self.selected_id} | cand={largest.employee_id} "
                f"| count={self._candidate_count}/{self.switch_frames}"
            )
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
        t_upd = time.perf_counter()
        self.selected_face = selected_face
        if selected_face is not None:
            self.last_result_time = result_timestamp if result_timestamp is not None else time.time()

        # Kiểm tra liên tục cho liveness_passed (cả employee_id lẫn bbox IoU)
        if self.liveness_passed_employee_id is not None:
            iou_val = (
                _bbox_iou(self.liveness_passed_bbox, selected_face.detected_face.bbox)
                if (selected_face is not None and self.liveness_passed_bbox is not None)
                else 0.0
            )
            liveness_ok = (
                selected_face is not None
                and selected_face.employee_id == self.liveness_passed_employee_id
                and self.liveness_passed_bbox is not None
                and iou_val >= self.min_iou
            )
            if not liveness_ok:
                logger.debug(
                    f"Liveness continuity FAILED | prev={self.liveness_passed_employee_id} "
                    f"| cur={selected_face.employee_id if selected_face else None} | iou={iou_val:.3f}"
                )
                self.liveness_passed_employee_id = None
                self.liveness_passed_bbox = None
            else:
                self.liveness_passed_bbox = selected_face.detected_face.bbox

        logger.debug(
            f"update_tracking | emp={selected_face.employee_id if selected_face else None} "
            f"| state={self.state.value} | dt={(time.perf_counter() - t_upd)*1000:.2f}ms"
        )

        if self.state == SessionState.PENDING_CONFIRM:
            same_id = selected_face is not None and selected_face.employee_id == self.pending_employee_id
            continuous_box = (
                same_id
                and self.pending_bbox is not None
                and _bbox_iou(self.pending_bbox, selected_face.detected_face.bbox) >= self.min_iou
            )
            if not continuous_box:
                logger.debug(
                    f"PENDING_CONFIRM cancelled (continuity/IoU failed) | pending={self.pending_employee_id} "
                    f"| cur={selected_face.employee_id if selected_face else None}"
                )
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

        logger.debug(
            f"session.confirm() called | emp={emp_id} | action={action} | liveness_ok={self.liveness_passed_employee_id == emp_id}"
        )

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
        except Exception as exc:
            logger.exception(f"Database operation failed in confirm() for emp={emp_id}: {exc}")
            self.status_message = "Lỗi cơ sở dữ liệu khi chấm công"
            return {"action": "error", "message": self.status_message}

        self.status_message = res.get("message", "")
        return res


class AttendanceNotification:
    """Quản lý thông báo kết quả chấm công trên màn hình trong đúng 3 giây."""

    def __init__(self, duration_sec: float = 3.0):
        self.duration_sec = duration_sec
        self.active: bool = False
        self.is_success: bool = False
        self.title: str = ""
        self.detail: str = ""
        self.expires_at: float = 0.0

    def show_result(
        self,
        res: Dict[str, Any],
        full_name: str,
        now: Optional[float] = None,
    ) -> None:
        cur = now if now is not None else time.time()
        action = res.get("action")
        if action in ("check_in", "check_out"):
            self.is_success = True
            self.title = "CHẤM CÔNG THÀNH CÔNG"
            action_lbl = "CHECK IN" if action == "check_in" else "CHECK OUT"
            time_str = res.get("check_in_vn") if action == "check_in" else res.get("check_out_vn")
            date_str = res.get("date") or ""
            dt_str = f"{date_str} {time_str or ''}".strip()
            self.detail = f"{full_name} | {action_lbl} | {dt_str}"
        else:
            self.is_success = False
            self.title = "CHẤM CÔNG THẤT BẠI"
            self.detail = res.get("message") or "Không thể ghi nhận chấm công"

        self.active = True
        self.expires_at = cur + self.duration_sec

    def is_active(self, now: Optional[float] = None) -> bool:
        if not self.active:
            return False
        cur = now if now is not None else time.time()
        return cur < self.expires_at

    def clear_if_expired(self, now: Optional[float] = None) -> bool:
        """Trả về True nếu thông báo vừa hết hạn và được xóa."""
        if not self.active:
            return False
        cur = now if now is not None else time.time()
        if cur >= self.expires_at:
            self.active = False
            self.title = ""
            self.detail = ""
            self.expires_at = 0.0
            return True
        return False
