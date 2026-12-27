"""Vietnamese UI presentation mapping strictly from structured Kiosk enums.

All business logic branches exclusively on enums; this module translates enum values
into human-readable Vietnamese labels, status badge levels, and hex colors for display.
"""

from typing import Tuple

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
    LivenessChallengeKind,
    LivenessPhase,
    LivenessSnapshot,
    WorkerErrorCode,
    WorkerErrorEvent,
)

FACE_STATUS_COLORS = {
    KioskFaceStatus.RECOGNIZED: "#10B981",
    KioskFaceStatus.UNKNOWN: "#EF4444",
    KioskFaceStatus.LOW_QUALITY: "#F59E0B",
    KioskFaceStatus.AMBIGUOUS: "#EAB308",
    KioskFaceStatus.QDRANT_UNAVAILABLE: "#F97316",
    KioskFaceStatus.METADATA_UNAVAILABLE: "#F97316",
    KioskFaceStatus.GENERATION_INCONSISTENT: "#F97316",
    KioskFaceStatus.ERROR: "#94A3B8",
}

SELECTED_FACE_COLOR = "#38BDF8"
PRIORITY_ZONE_COLOR = "#10B981"


def format_face_label(face: KioskFaceItem) -> str:
    """Return a concise Vietnamese display label for a detected face bounding box."""
    if face.status == KioskFaceStatus.RECOGNIZED:
        name = face.full_name or face.employee_id or "Nhân viên"
        pct = int(round(face.similarity * 100.0))
        prefix = "★ " if face.is_selected else ""
        return f"{prefix}{name} ({pct}%)"
    if face.status == KioskFaceStatus.UNKNOWN:
        return "Người lạ"
    if face.status == KioskFaceStatus.LOW_QUALITY:
        return "Chất lượng thấp"
    if face.status == KioskFaceStatus.AMBIGUOUS:
        return "Chưa rõ danh tính"
    if face.status == KioskFaceStatus.QDRANT_UNAVAILABLE:
        return "Mất kết nối Qdrant"
    if face.status == KioskFaceStatus.METADATA_UNAVAILABLE:
        return "Lỗi metadata"
    if face.status == KioskFaceStatus.GENERATION_INCONSISTENT:
        return "Dữ liệu không đồng nhất"
    return "Lỗi nhận diện"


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


def format_session_status(
    camera_state: CameraState,
    session_state: KioskSessionState,
    liveness: LivenessSnapshot,
    require_liveness: bool,
) -> Tuple[str, str]:
    """Return (label, badge_level) for the main recognition status badge."""
    if camera_state in (CameraState.STOPPED, CameraState.STARTING):
        return format_camera_status(camera_state)
    if camera_state == CameraState.RECONNECTING:
        return ("Đang kết nối lại camera...", "warning")
    if camera_state == CameraState.ERROR:
        return ("Mất kết nối camera", "danger")

    if session_state == KioskSessionState.PENDING_CONFIRM:
        return ("Chờ xác nhận chấm công", "warning")
    if session_state == KioskSessionState.TRACKING:
        if require_liveness and liveness.phase != LivenessPhase.PASSED:
            if liveness.phase == LivenessPhase.TOO_DARK or liveness.too_dark:
                return ("Quá tối để xác thực khuôn mặt", "danger")
            if liveness.phase == LivenessPhase.SPOOF_SUSPECTED:
                return ("Chưa đạt kiểm tra người thật", "danger")
            if liveness.phase == LivenessPhase.LOCKED:
                return ("Tạm khóa xác thực", "danger")
            return ("Đang xác thực người thật", "info")
        return ("Sẵn sàng chấm công", "success")
    return ("Đưa khuôn mặt vào vùng ưu tiên", "info")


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
        return "Đưa khuôn mặt vào vùng ưu tiên để bắt đầu."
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
    if reason in (
        AttendanceBlockReason.LIVENESS_PENDING,
        AttendanceBlockReason.LIVENESS_LOCKED,
        AttendanceBlockReason.LIVENESS_TIMED_OUT,
    ):
        text, _level = format_liveness_instruction(liveness, require_liveness)
        return text
    if reason == AttendanceBlockReason.PENDING_CONFIRMATION:
        return "Nhấn 'Xác nhận' để hoàn tất chấm công."
    if reason == AttendanceBlockReason.SUBMITTING:
        return "Đang ghi nhận chấm công..."
    return ""


def format_liveness_instruction(liveness: LivenessSnapshot, require_liveness: bool) -> Tuple[str, str]:
    """Return (instruction_text, badge_level) driven strictly by LivenessPhase and LivenessChallengeKind."""
    if not require_liveness:
        return ("Xác thực người thật: Tắt", "neutral")

    if liveness.phase == LivenessPhase.TOO_DARK or liveness.too_dark:
        return ("Quá tối để xác thực khuôn mặt — vui lòng bật thêm đèn", "danger")
    if liveness.phase == LivenessPhase.PASSED:
        return ("Xác thực người thật thành công", "success")
    if liveness.phase == LivenessPhase.TIMED_OUT:
        if liveness.wrong_turn:
            return ("Bạn quay ngược hướng. Nhìn thẳng để làm lại", "danger")
        return ("Hết giờ. Nhìn thẳng để làm lại", "warning")
    if liveness.phase == LivenessPhase.RETURN_CENTER:
        return ("Hãy nhìn thẳng vào camera", "info")
    if liveness.phase == LivenessPhase.SPOOF_SUSPECTED:
        return ("Nghi ngờ ảnh/màn hình. Hãy nhìn thẳng, nơi đủ sáng", "danger")
    if liveness.phase == LivenessPhase.LOCKED:
        return (f"Quay ngược hướng nhiều lần. Thử lại sau {max(1, int(round(liveness.remaining_sec)))}s", "danger")
    if liveness.phase == LivenessPhase.CHALLENGE_ACTIVE:
        challenge_texts = {
            LivenessChallengeKind.TURN_LEFT: "Quay đầu sang TRÁI của bạn",
            LivenessChallengeKind.TURN_RIGHT: "Quay đầu sang PHẢI của bạn",
            LivenessChallengeKind.MOVE_CLOSER: "Vui lòng tiến SÁT camera hơn",
        }
        base = challenge_texts.get(liveness.challenge, "Vui lòng thực hiện chuyển động khuôn mặt")
        sec = max(0, int(round(liveness.remaining_sec)))
        prefix = f"Bước {liveness.step}/{liveness.total_steps}: " if liveness.total_steps > 1 else ""
        return (f"{prefix}{base} ({sec}s)", "warning")
    return ("Đứng vào vùng ưu tiên để bắt đầu xác thực", "neutral")


def format_action_label(action: AttendanceAction) -> str:
    if action == AttendanceAction.CHECK_IN:
        return "CHẤM CÔNG VÀO (CHECK-IN)"
    return "CHẤM CÔNG RA (CHECK-OUT)"


def format_cancel_reason(reason: CancelReason) -> str:
    mapping = {
        CancelReason.USER_CANCELLED: "Người dùng đã hủy xác nhận chấm công.",
        CancelReason.FACE_LOST: "Đã tự động hủy xác nhận vì khuôn mặt rời khỏi khung hình.",
        CancelReason.IDENTITY_CHANGED: "Đã tự động hủy xác nhận vì danh tính khuôn mặt thay đổi.",
        CancelReason.BBOX_DISCONTINUITY: "Đã tự động hủy xác nhận vì vị trí khuôn mặt không liên tục.",
        CancelReason.STALE_RESULT: "Đã tự động hủy xác nhận vì dữ liệu nhận diện đã quá hạn.",
        CancelReason.LIVENESS_LOST: "Đã tự động hủy xác nhận vì mất trạng thái xác thực người thật.",
        CancelReason.SERVICE_ERROR: "Đã tự động hủy xác nhận do lỗi kết nối dịch vụ.",
    }
    return mapping.get(reason, "Đã hủy xác nhận chấm công.")


def format_feedback(feedback: AttendanceFeedback) -> Tuple[str, str, str]:
    """Return (badge_text, badge_level, detail_text) for attendance result panel."""
    if feedback.status == AttendanceFeedbackStatus.NONE:
        return ("Chưa có dữ liệu", "neutral", "")

    if feedback.status == AttendanceFeedbackStatus.SUCCESS:
        action_text = format_action_label(feedback.action) if feedback.action else "CHẤM CÔNG"
        parts = [p for p in (feedback.full_name, feedback.employee_id, action_text, feedback.timestamp_str) if p]
        if feedback.work_duration:
            parts.append(f"Thời lượng: {feedback.work_duration}")
        return ("Chấm công thành công", "success", " • ".join(parts))

    if feedback.status == AttendanceFeedbackStatus.CANCELLED:
        return ("Đã hủy xác nhận", "warning", format_cancel_reason(feedback.cancel_reason))

    if feedback.status == AttendanceFeedbackStatus.REJECTED:
        detail = feedback.message or "Yêu cầu chấm công bị từ chối."
        return ("Chấm công bị từ chối", "warning", detail)

    detail = feedback.message or "Không thể ghi nhận chấm công do lỗi hệ thống."
    return ("Lỗi chấm công", "danger", detail)


def format_worker_error(event: WorkerErrorEvent) -> Tuple[str, str]:
    """Return (warning_banner_text, severity_level) from structured WorkerErrorCode."""
    code = event.code
    if code == WorkerErrorCode.CAMERA_OPEN_FAILED:
        return ("Không thể mở camera. Kiểm tra thiết bị camera và nhấn 'Kết nối lại Camera'.", "danger")
    if code == WorkerErrorCode.CAMERA_DISCONNECTED:
        return ("Camera bị ngắt kết nối. Nhấn 'Kết nối lại Camera' để khôi phục luồng hình ảnh.", "danger")
    if code == WorkerErrorCode.CAMERA_IN_USE:
        return ("Camera đang được sử dụng bởi chức năng khác (ví dụ: Đăng ký nhân viên).", "warning")
    if code == WorkerErrorCode.QDRANT_UNAVAILABLE:
        return ("Mất kết nối cơ sở dữ liệu vector Qdrant. Không thể nhận diện khuôn mặt lúc này.", "danger")
    if code == WorkerErrorCode.METADATA_UNAVAILABLE:
        return ("Không thể đọc metadata nhận diện từ Qdrant. Vui lòng kiểm tra trạng thái dịch vụ.", "danger")
    if code == WorkerErrorCode.GENERATION_INCONSISTENT:
        return ("Dữ liệu thế hệ nhân viên không đồng nhất. Liên hệ quản trị viên để đồng bộ.", "warning")
    if code == WorkerErrorCode.BACKEND_NOT_INITIALIZED:
        return ("Hệ thống nhận diện chưa được khởi tạo. Vui lòng khởi động backend trước khi chấm công.", "warning")
    if code == WorkerErrorCode.RECOGNITION_ERROR:
        return ("Lỗi xử lý nhận diện tạm thời. Hệ thống sẽ tự phục hồi ở khung hình kế tiếp.", "warning")
    if code == WorkerErrorCode.ATTENDANCE_DB_ERROR:
        return ("Lỗi ghi cơ sở dữ liệu chấm công. Vui lòng thử lại.", "danger")
    return ("Đã xảy ra sự cố tạm thời ở mô-đun Kiosk.", "warning")
