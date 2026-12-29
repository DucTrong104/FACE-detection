"""Chuyển trạng thái màn hình chấm công thành câu chữ và vòng quét để hiển thị. Không chứa logic nghiệp vụ."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from application.workers.kiosk_models import (
    AttendanceAction,
    AttendanceBlockReason,
    AttendanceFeedback,
    AttendanceFeedbackStatus,
    CameraState,
    CancelReason,
    KioskFaceStatus,
    KioskLightingStatus,
    KioskSessionState,
    KioskUIState,
    LivenessChallengeKind,
    LivenessPhase,
    LivenessSnapshot,
    WorkerErrorCode,
    WorkerErrorEvent,
)
from ui.kiosk.camera_view import FULL_RING, LEFT, RIGHT, Arc

_SIDE_ANGLE = {LivenessChallengeKind.TURN_LEFT: LEFT, LivenessChallengeKind.TURN_RIGHT: RIGHT}


@dataclass(frozen=True)
class KioskScene:
    """Toàn bộ những gì người đứng trước camera nhìn thấy."""

    headline: str
    detail: str = ""
    arcs: List[Arc] = field(default_factory=list)
    tone: str = "ok"
    hint: Optional[float] = None
    success: bool = False


_LIGHTING_TEXT = {
    "dark": "Môi trường quá tối. Hãy bật thêm đèn hoặc quay mặt về phía có ánh sáng.",
    "bright": "Ánh sáng quá gắt. Hãy tránh đèn hoặc nắng chiếu thẳng vào mặt.",
    "backlit": "Đang bị ngược sáng nên khuôn mặt bị tối. Đừng đứng quay lưng vào cửa sổ hoặc đèn.",
}


def format_lighting(issue: str) -> str:
    """Câu nhắc về ánh sáng, hoặc chuỗi rỗng nếu ánh sáng ổn."""
    return _LIGHTING_TEXT.get(issue, "")


def format_camera_status(camera_state: CameraState) -> Tuple[str, str]:
    """Return (label, badge_level) for the current camera lifecycle state."""
    mapping = {
        CameraState.STOPPED: ("Camera đang tắt", "neutral"),
        CameraState.STARTING: ("Đang kết nối camera...", "info"),
        CameraState.RUNNING: ("Camera đang hoạt động", "success"),
        CameraState.RECONNECTING: ("Đang thử kết nối lại camera...", "warning"),
        CameraState.ERROR: ("Lỗi kết nối camera", "danger"),
    }
    return mapping.get(camera_state, ("Trạng thái không xác định", "neutral"))


def format_work_duration(hhmmss: str) -> str:
    """"08:12:30" -> "8 giờ 12 phút"."""
    try:
        hours, minutes, _seconds = (int(p) for p in hhmmss.split(":"))
    except ValueError:
        return hhmmss
    if hours:
        return f"{hours} giờ {minutes} phút" if minutes else f"{hours} giờ"
    return f"{minutes} phút"


def format_lighting_status(lighting: KioskLightingStatus) -> Tuple[str, str]:
    """Return (vietnamese_guidance, badge_level) for the measured lighting/quality state."""
    mapping = {
        KioskLightingStatus.NORMAL: ("Ánh sáng ổn định", "success"),
        KioskLightingStatus.LOW_LIGHT: ("Ánh sáng yếu — hãy quay mặt về phía màn hình", "warning"),
        KioskLightingStatus.TOO_DARK: ("Quá tối để xác thực khuôn mặt — vui lòng bật thêm đèn", "danger"),
        KioskLightingStatus.BLURRY: ("Ảnh hơi nhòe do thiếu sáng — giữ yên 1–2 giây", "warning"),
        KioskLightingStatus.GLARE: ("Ngược sáng / chói lóa — tránh nguồn sáng chiếu thẳng", "warning"),
    }
    return mapping.get(lighting, ("Ánh sáng ổn định", "neutral"))


def format_block_reason(
    reason: AttendanceBlockReason,
    liveness: LivenessSnapshot,
    require_liveness: bool = True,
) -> str:
    """Return a concise Vietnamese explanation of why attendance cannot be submitted yet."""
    if reason == AttendanceBlockReason.NONE:
        return ""
    if reason == AttendanceBlockReason.CAMERA_NOT_READY:
        return "Camera chưa sẵn sàng."
    if reason == AttendanceBlockReason.BACKEND_ERROR:
        return "Hệ thống nhận diện đang gặp lỗi kết nối."
    if reason == AttendanceBlockReason.NO_FACE_IN_ZONE:
        return "Đưa khuôn mặt vào vòng tròn để bắt đầu."
    if reason == AttendanceBlockReason.TOO_DARK:
        return "Quá tối để xác thực khuôn mặt — vui lòng bật thêm đèn hoặc bật Đèn trợ sáng màn hình."
    if reason == AttendanceBlockReason.BLURRY:
        return "Ảnh hơi nhòe do thiếu sáng — giữ yên 1–2 giây."
    if reason == AttendanceBlockReason.LOW_QUALITY_FACE:
        return "Chất lượng khuôn mặt chưa đủ — hãy nhìn thẳng và quay mặt về phía màn hình."
    if reason == AttendanceBlockReason.FACE_UNKNOWN:
        return "Chưa nhận diện được nhân viên — nhìn thẳng và giữ khoảng cách phù hợp."
    if reason == AttendanceBlockReason.FACE_AMBIGUOUS:
        return "Chưa xác định rõ danh tính — vui lòng giữ yên và nhìn thẳng."
    if reason == AttendanceBlockReason.LIVENESS_RETURN_CENTER:
        return "Hãy nhìn thẳng vào camera để hoàn tất xác thực."
    if reason == AttendanceBlockReason.LIVENESS_SPOOF_SUSPECTED:
        return "Chưa đạt kiểm tra người thật — hãy nhìn thẳng, bật thêm đèn hoặc bật Đèn trợ sáng."
    if reason == AttendanceBlockReason.LIVENESS_LOCKED:
        seconds = max(1, int(round(liveness.remaining_sec)))
        return f"Quay ngược hướng nhiều lần. Thử lại sau {seconds} giây."
    if reason == AttendanceBlockReason.LIVENESS_TIMED_OUT:
        return "Hết thời gian xác thực. Hãy nhìn thẳng để làm lại."
    if reason == AttendanceBlockReason.LIVENESS_PENDING:
        return "Đang xác thực người thật..."
    if reason == AttendanceBlockReason.PENDING_CONFIRMATION:
        return "Nhấn 'Xác nhận' để hoàn tất chấm công."
    if reason == AttendanceBlockReason.SUBMITTING:
        return "Đang ghi nhận chấm công..."
    return ""


def format_action_label(action: AttendanceAction) -> str:
    if action == AttendanceAction.CHECK_IN:
        return "Chấm công vào"
    return "Chấm công ra"


def format_cancel_reason(reason: CancelReason) -> str:
    mapping = {
        CancelReason.USER_CANCELLED: "Bạn đã hủy lượt chấm công này.",
        CancelReason.FACE_LOST: "Khuôn mặt rời khỏi khung hình.",
        CancelReason.IDENTITY_CHANGED: "Có người khác đứng vào khung hình.",
        CancelReason.BBOX_DISCONTINUITY: "Khuôn mặt di chuyển quá nhanh.",
        CancelReason.STALE_RESULT: "Máy xử lý chậm hơn bình thường.",
        CancelReason.LIVENESS_LOST: "Cần xác thực khuôn mặt lại.",
        CancelReason.SERVICE_ERROR: "Mất kết nối dữ liệu nhân viên.",
    }
    return mapping.get(reason, "Lượt chấm công đã bị hủy.")


def describe_feedback(feedback: AttendanceFeedback) -> Optional[KioskScene]:
    """Kết quả vừa chấm công, hoặc None nếu không có gì để báo."""
    who = feedback.full_name or feedback.employee_id or ""
    if feedback.status == AttendanceFeedbackStatus.SUCCESS:
        clock = feedback.timestamp_str.split(" ")[-1][:5]
        verb = "Đã ra" if feedback.action == AttendanceAction.CHECK_OUT else "Đã vào"
        detail = who
        if feedback.action == AttendanceAction.CHECK_OUT and feedback.work_duration:
            detail = f"{who}, làm được {format_work_duration(feedback.work_duration)}"
        return KioskScene(f"{verb} lúc {clock}", detail, [FULL_RING], success=True)
    if feedback.status == AttendanceFeedbackStatus.REJECTED:
        return KioskScene("Chưa ghi nhận", feedback.message or "Yêu cầu bị từ chối.", [FULL_RING], "warn")
    if feedback.status == AttendanceFeedbackStatus.CANCELLED:
        return KioskScene("Hãy thử lại", format_cancel_reason(feedback.cancel_reason), tone="warn")
    if feedback.status == AttendanceFeedbackStatus.ERROR:
        return KioskScene("Lỗi khi lưu", feedback.message or "Chưa lưu được chấm công.", [FULL_RING], "bad")
    return None


def _describe_liveness(state: KioskUIState, who: str) -> KioskScene:
    live = state.liveness
    span = 90.0 if live.total_steps > 1 else 180.0
    done: List[Arc] = [(_SIDE_ANGLE[c], span, 1.0) for c in live.completed if c in _SIDE_ANGLE]
    if live.phase == LivenessPhase.TOO_DARK or live.too_dark:
        return KioskScene(
            "Quá tối để xác thực khuôn mặt",
            "Vui lòng bật thêm đèn hoặc bật Đèn trợ sáng màn hình.",
            [FULL_RING],
            "bad",
        )
    if live.too_close:
        return KioskScene("Lùi ra xa một chút", who, tone="warn")
    if live.phase == LivenessPhase.PASSED:
        return KioskScene("Đã xác thực", who, [FULL_RING])
    if live.phase == LivenessPhase.CHALLENGE_ACTIVE and live.challenge in _SIDE_ANGLE:
        side = _SIDE_ANGLE[live.challenge]
        # Bước mới cùng hướng với bước trước: cung đó sáng lại từ đầu
        arcs = [a for a in done if a[0] != side] + [(side, span, live.turn_progress)]
        word = "trái" if live.challenge == LivenessChallengeKind.TURN_LEFT else "phải"
        again = " lần nữa" if live.challenge in live.completed else ""
        return KioskScene(f"Quay đầu sang {word}{again}", who, arcs, hint=side)
    if live.phase == LivenessPhase.TIMED_OUT:
        reason = "Bạn vừa quay ngược hướng." if live.wrong_turn else "Đã hết thời gian."
        return KioskScene("Nhìn thẳng để làm lại", reason, [FULL_RING], "warn")
    if live.phase == LivenessPhase.LOCKED:
        seconds = max(1, int(round(live.remaining_sec)))
        return KioskScene(f"Thử lại sau {seconds} giây", "Đã quay ngược hướng nhiều lần.", [FULL_RING], "bad")
    if live.phase == LivenessPhase.SPOOF_SUSPECTED:
        return KioskScene("Phát hiện màn hình / giả mạo", "Hãy bỏ điện thoại hoặc ảnh ra, nhìn thẳng, nơi đủ sáng.", [FULL_RING], "bad")
    return KioskScene("Nhìn thẳng vào camera", who, done)


def describe_state(state: KioskUIState) -> KioskScene:
    """Chọn đúng một thông điệp quan trọng nhất cho thời điểm này."""
    if state.camera_state != CameraState.RUNNING:
        return KioskScene(format_camera_status(state.camera_state)[0])
    result = describe_feedback(state.feedback)
    if result is not None:
        return result
    who = ""
    if state.selected_employee_id:
        name = state.selected_full_name or state.selected_employee_id
        who = f"{name}, {state.selected_employee_id}"
    if state.already_recorded and not state.is_submitting:
        return KioskScene("Đã ghi nhận", "Bạn có thể rời đi.", [FULL_RING])
    if state.session_state == KioskSessionState.PENDING_CONFIRM or state.is_submitting:
        return KioskScene("Đang ghi nhận", who, [FULL_RING])
    if state.lighting_status == KioskLightingStatus.TOO_DARK:
        return KioskScene(
            "Quá tối để xác thực khuôn mặt",
            "Vui lòng bật thêm đèn hoặc bật Đèn trợ sáng màn hình.",
            [FULL_RING],
            "bad",
        )
    if state.require_liveness and state.liveness.phase != LivenessPhase.INACTIVE:
        return _describe_liveness(state, who)
    if who:
        return KioskScene("Nhìn thẳng vào camera" if state.require_liveness else "Đã nhận ra bạn", who)
    statuses = {f.status for f in state.faces}
    if KioskFaceStatus.LOW_QUALITY in statuses and state.lighting_status == KioskLightingStatus.BLURRY:
        return KioskScene("Ảnh hơi nhòe do thiếu sáng", "Giữ yên 1–2 giây và nhìn thẳng vào camera.", tone="warn")
    if KioskFaceStatus.AMBIGUOUS in statuses:
        return KioskScene("Chưa rõ là ai", "Khuôn mặt này khớp nhiều mã nhân viên. Hãy báo quản trị viên.", tone="warn")
    if KioskFaceStatus.UNKNOWN in statuses:
        return KioskScene("Chưa nhận ra bạn", "Hãy nhìn thẳng và tháo kính râm, khẩu trang. Nếu chưa đăng ký, hãy báo quản trị viên.")
    if state.lighting_status == KioskLightingStatus.LOW_LIGHT:
        return KioskScene("Đưa khuôn mặt vào vòng tròn", "Ánh sáng yếu — hãy quay mặt về phía màn hình.", tone="warn")
    if state.lighting_status == KioskLightingStatus.BLURRY:
        return KioskScene("Đưa khuôn mặt vào vòng tròn", "Ảnh hơi nhòe do thiếu sáng — giữ yên 1–2 giây.", tone="warn")
    if state.lighting_status == KioskLightingStatus.GLARE:
        return KioskScene("Đưa khuôn mặt vào vòng tròn", "Ngược sáng / chói lóa — tránh nguồn sáng chiếu thẳng.", tone="warn")
    return KioskScene("Đưa khuôn mặt vào vòng tròn")


def format_worker_error(event: WorkerErrorEvent) -> Tuple[str, str]:
    """Return (warning_banner_text, severity_level) from structured WorkerErrorCode."""
    code = event.code
    if code == WorkerErrorCode.CAMERA_OPEN_FAILED:
        return ("Không mở được camera. Kiểm tra dây cắm rồi bấm Kết nối lại.", "danger")
    if code == WorkerErrorCode.CAMERA_DISCONNECTED:
        return ("Camera bị ngắt. Bấm Kết nối lại để tiếp tục.", "danger")
    if code == WorkerErrorCode.CAMERA_IN_USE:
        return ("Camera đang được dùng ở cửa sổ khác.", "warning")
    if code == WorkerErrorCode.QDRANT_UNAVAILABLE:
        return ("Mất kết nối dữ liệu khuôn mặt (Qdrant). Chưa thể nhận diện lúc này.", "danger")
    if code == WorkerErrorCode.METADATA_UNAVAILABLE:
        return ("Không đọc được dữ liệu khuôn mặt (Qdrant). Hãy báo quản trị viên.", "danger")
    if code == WorkerErrorCode.GENERATION_INCONSISTENT:
        return ("Dữ liệu nhân viên đang được cập nhật. Hãy thử lại sau ít giây.", "warning")
    if code == WorkerErrorCode.BACKEND_NOT_INITIALIZED:
        return ("Ứng dụng đang khởi động. Vui lòng chờ.", "warning")
    if code == WorkerErrorCode.RECOGNITION_ERROR:
        return ("Nhận diện gặp lỗi tạm thời, đang thử lại.", "warning")
    if code == WorkerErrorCode.ATTENDANCE_DB_ERROR:
        return ("Chưa lưu được chấm công. Vui lòng thử lại.", "danger")
    return ("Có sự cố tạm thời, đang thử lại.", "warning")
