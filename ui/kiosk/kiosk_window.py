"""Màn hình chấm công: vòng quét khuôn mặt, một câu hướng dẫn và kết quả."""

from datetime import datetime
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QHideEvent, QShowEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from application.controllers.kiosk_controller import KioskController
from application.workers.kiosk_models import (
    AttendanceAction,
    AttendanceBlockReason,
    AttendanceFeedback,
    AttendanceFeedbackStatus,
    CameraFramePayload,
    CameraState,
    KioskLightingStatus,
    KioskUIState,
    PendingConfirmation,
    WorkerErrorCode,
    WorkerErrorEvent,
)

_CAMERA_ERROR_CODES = frozenset({
    WorkerErrorCode.CAMERA_OPEN_FAILED,
    WorkerErrorCode.CAMERA_DISCONNECTED,
    WorkerErrorCode.CAMERA_IN_USE,
})
_DIM_LIGHTING_STATES = frozenset({
    KioskLightingStatus.LOW_LIGHT,
    KioskLightingStatus.TOO_DARK,
    KioskLightingStatus.BLURRY,
})
from ui.components.status_badge import StatusBadge
from ui.kiosk.camera_view import CameraViewportWidget
from ui.kiosk.lighting_notice import LightingNotice
from ui.kiosk.presentation import (
    describe_state,
    format_action_label,
    format_lighting,
    format_lighting_status,
    format_worker_error,
)

_WEEKDAYS = ("Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật")


class KioskWindow(QWidget):
    """Attendance Kiosk view driven exclusively by `KioskController` signals & structured enums."""

    switch_to_admin = Signal()
    # Hysteresis chống nhấp nháy màn hình khi bật/tắt đèn trợ sáng tự động
    FILL_LIGHT_ON_STREAK = 4
    FILL_LIGHT_OFF_STREAK = 10

    def __init__(
        self,
        controller: KioskController,
        parent=None,
        auto_start_on_show: bool = True,
        feedback_duration_ms: int = 4000,
    ):
        super().__init__(parent)
        self.setObjectName("KioskWindowRoot")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.controller = controller
        self._auto_start_on_show = bool(auto_start_on_show)
        self._feedback_duration_ms = max(500, int(feedback_duration_ms))
        self._shut_down = False
        self._last_state_version: int = -1
        self._fill_light_auto_enabled: bool = bool(getattr(controller, "auto_fill_light", True))
        self._fill_light_manual: Optional[bool] = None
        self._fill_light_active: bool = False
        self._low_light_streak: int = 0
        self._normal_light_streak: int = 0

        self.setObjectName("Kiosk")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(36, 28, 36, 32)
        layout.setSpacing(0)

        # --- Đồng hồ và nút phụ ---
        header = QHBoxLayout()
        header.setSpacing(10)
        clock_box = QVBoxLayout()
        clock_box.setSpacing(0)
        self.clock_label = QLabel()
        self.clock_label.setObjectName("KioskClock")
        self.date_label = QLabel()
        self.date_label.setObjectName("KioskDate")
        clock_box.addWidget(self.clock_label)
        clock_box.addWidget(self.date_label)
        header.addLayout(clock_box)
        header.addStretch(1)

        self.fill_light_btn = QPushButton("Đèn trợ sáng màn hình")
        self.fill_light_btn.setCheckable(True)
        self.fill_light_btn.clicked.connect(self._on_fill_light_toggled)
        header.addWidget(self.fill_light_btn, 0, Qt.AlignmentFlag.AlignTop)

        self.camera_toggle_btn = QPushButton("Bật camera")
        self.camera_toggle_btn.clicked.connect(self._on_camera_toggle_clicked)
        header.addWidget(self.camera_toggle_btn, 0, Qt.AlignmentFlag.AlignTop)
        self.admin_btn = QPushButton("Quản trị")
        self.admin_btn.clicked.connect(self._on_switch_to_admin_clicked)
        header.addWidget(self.admin_btn, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(header)

        # --- Cảnh báo camera / dữ liệu ---
        self.warning_banner = QFrame()
        self.warning_banner.setObjectName("WarningBanner")
        banner_layout = QHBoxLayout(self.warning_banner)
        banner_layout.setContentsMargins(16, 10, 10, 10)
        banner_layout.setSpacing(12)
        self.warning_label = QLabel("")
        self.warning_label.setWordWrap(True)
        banner_layout.addWidget(self.warning_label, 1)
        self.reconnect_btn = QPushButton("Kết nối lại")
        self.reconnect_btn.clicked.connect(self._on_reconnect_clicked)
        self.reconnect_btn.setVisible(False)
        banner_layout.addWidget(self.reconnect_btn)
        self.warning_banner.setVisible(False)
        layout.addSpacing(8)
        layout.addWidget(self.warning_banner)

        # --- Nhắc về ánh sáng (giữ chỗ sẵn để vòng quét không nhảy khi dòng này hiện hoặc ẩn) ---
        self.lighting_label = LightingNotice()
        layout.addSpacing(8)
        layout.addWidget(self.lighting_label, 0, Qt.AlignmentFlag.AlignHCenter)

        # --- Vòng quét ---
        self.camera_view = CameraViewportWidget()
        layout.addWidget(self.camera_view, 1)
        layout.addSpacing(14)

        self.lighting_badge = StatusBadge("Ánh sáng ổn định", level="success")
        self.lighting_badge.setVisible(False)
        head_badge_row = QHBoxLayout()
        head_badge_row.addStretch(1)
        head_badge_row.addWidget(self.lighting_badge)
        head_badge_row.addStretch(1)
        layout.addLayout(head_badge_row)
        layout.addSpacing(6)

        self.headline_label = QLabel("")
        self.headline_label.setObjectName("KioskHeadline")
        self.headline_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.headline_label.setWordWrap(True)
        layout.addWidget(self.headline_label)
        self.employee_label = QLabel("")
        self.employee_label.setObjectName("KioskDetail")
        self.employee_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.employee_label.setWordWrap(True)
        # Giữ chỗ sẵn để vòng quét không nhảy khi câu chữ thay đổi
        self.employee_label.setMinimumHeight(30)
        layout.addWidget(self.employee_label)

        # --- Chỉ dùng khi AUTO_ATTENDANCE=false: tự chọn vào/ra và xác nhận ---
        self.manual_panel = QWidget()
        manual = QVBoxLayout(self.manual_panel)
        manual.setContentsMargins(0, 14, 0, 0)

        self.intent_row = QWidget()
        intents = QHBoxLayout(self.intent_row)
        intents.setContentsMargins(0, 0, 0, 0)
        intents.addStretch(1)
        self.check_in_btn = QPushButton("Chấm công vào")
        self.check_in_btn.setProperty("variant", "primary")
        self.check_in_btn.clicked.connect(lambda: self._on_intent_clicked(AttendanceAction.CHECK_IN))
        self.check_out_btn = QPushButton("Chấm công ra")
        self.check_out_btn.setProperty("variant", "primary")
        self.check_out_btn.clicked.connect(lambda: self._on_intent_clicked(AttendanceAction.CHECK_OUT))
        for btn in (self.check_in_btn, self.check_out_btn):
            btn.setEnabled(False)
            intents.addWidget(btn)
        intents.addStretch(1)
        manual.addWidget(self.intent_row)

        self.confirmation_panel = QWidget()
        confirm = QHBoxLayout(self.confirmation_panel)
        confirm.setContentsMargins(0, 0, 0, 0)
        confirm.setSpacing(10)
        confirm.addStretch(1)
        self.confirm_action_label = QLabel("")
        self.confirm_employee_label = QLabel("")
        self.confirm_btn = QPushButton("Xác nhận")
        self.confirm_btn.setProperty("variant", "primary")
        self.confirm_btn.clicked.connect(self._on_confirm_clicked)
        self.cancel_confirm_btn = QPushButton("Hủy")
        self.cancel_confirm_btn.clicked.connect(self._on_cancel_confirm_clicked)
        for widget in (
            self.confirm_action_label, self.confirm_employee_label, self.confirm_btn, self.cancel_confirm_btn,
        ):
            confirm.addWidget(widget)
        confirm.addStretch(1)
        self.confirmation_panel.setVisible(False)
        manual.addWidget(self.confirmation_panel)
        layout.addWidget(self.manual_panel)

        # --- Timers ---
        self._clock_timer = QTimer(self)
        self._clock_timer.timeout.connect(self._update_clock)
        self._clock_timer.start(1000)
        self._update_clock()

        self._feedback_timer = QTimer(self)
        self._feedback_timer.setSingleShot(True)
        self._feedback_timer.timeout.connect(self._on_feedback_timeout)

        # --- Signal Connections ---
        signals = self.controller.signals
        signals.frame_ready.connect(self._on_frame_ready)
        signals.state_changed.connect(self._on_state_changed)
        signals.worker_error.connect(self._on_worker_error)
        signals.attendance_completed.connect(self._on_attendance_completed)

        # Apply initial state snapshot
        self._apply_ui_state(self.controller.get_ui_state())

    # ------------------------------------------------------------------
    # Public Lifecycle Controls
    # ------------------------------------------------------------------

    def start_kiosk(self) -> None:
        self.controller.start_kiosk()

    def stop_kiosk(self) -> None:
        self.controller.stop_kiosk()
        self.camera_view.clear_feed()

    def shutdown(self) -> None:
        if self._shut_down:
            return
        self._shut_down = True
        if self._clock_timer.isActive():
            self._clock_timer.stop()
        if self._feedback_timer.isActive():
            self._feedback_timer.stop()
        signals = self.controller.signals
        for sig, slot in (
            (signals.frame_ready, self._on_frame_ready),
            (signals.state_changed, self._on_state_changed),
            (signals.worker_error, self._on_worker_error),
            (signals.attendance_completed, self._on_attendance_completed),
        ):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        self.controller.shutdown()

    # ------------------------------------------------------------------
    # Qt Events
    # ------------------------------------------------------------------

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        self.start_when_visible()

    def start_when_visible(self) -> None:
        """Tự mở camera khi màn hình Kiosk đang hiện và backend đã sẵn sàng."""
        if (
            self._auto_start_on_show
            and self.isVisible()
            and not self._shut_down
            and self.controller.is_backend_ready()
            and not self.controller.is_running
        ):
            self.start_kiosk()

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802
        if self.controller.is_running:
            self.stop_kiosk()
        super().hideEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self.shutdown()
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # UI Slots & Button Handlers
    # ------------------------------------------------------------------

    def _update_clock(self) -> None:
        now = datetime.now()
        self.clock_label.setText(now.strftime("%H:%M"))
        self.date_label.setText(f"{_WEEKDAYS[now.weekday()]}, {now.day} tháng {now.month}")

    def _on_camera_toggle_clicked(self) -> None:
        if self.controller.is_running:
            self.stop_kiosk()
        else:
            self.start_kiosk()

    @property
    def fill_light_active(self) -> bool:
        return self._fill_light_active

    def set_fill_light_manual(self, enabled: Optional[bool]) -> None:
        """Đặt chế độ đèn trợ sáng màn hình: True=Bật, False=Tắt, None=Tự động."""
        self._fill_light_manual = enabled
        if enabled is not None:
            self._apply_fill_light(bool(enabled))
        else:
            self._apply_fill_light(self._low_light_streak >= self.FILL_LIGHT_ON_STREAK)

    def _on_fill_light_toggled(self, checked: bool) -> None:
        self.set_fill_light_manual(bool(checked))

    def _update_auto_fill_light(self, lighting_status: KioskLightingStatus) -> None:
        if lighting_status in _DIM_LIGHTING_STATES:
            self._low_light_streak += 1
            self._normal_light_streak = 0
        else:
            self._normal_light_streak += 1
            self._low_light_streak = 0

        if self._fill_light_manual is not None:
            self._apply_fill_light(self._fill_light_manual)
            return

        if not self._fill_light_auto_enabled:
            self._apply_fill_light(False)
            return

        if not self._fill_light_active and self._low_light_streak >= self.FILL_LIGHT_ON_STREAK:
            self._apply_fill_light(True)
        elif self._fill_light_active and self._normal_light_streak >= self.FILL_LIGHT_OFF_STREAK:
            self._apply_fill_light(False)

    def _apply_fill_light(self, active: bool) -> None:
        flag = bool(active)
        changed = flag != self._fill_light_active
        self._fill_light_active = flag
        self.camera_view.set_fill_light_active(flag)
        self.fill_light_btn.blockSignals(True)
        self.fill_light_btn.setChecked(flag)
        self.fill_light_btn.setText("Đèn trợ sáng: BẬT" if flag else "Đèn trợ sáng màn hình")
        self.fill_light_btn.blockSignals(False)
        if changed:
            if flag:
                self.setStyleSheet(
                    "QWidget#Kiosk { background-color: #FFFBEB; }"
                    "QLabel#KioskClock, QLabel#KioskDate, QLabel#KioskHeadline, QLabel#KioskDetail "
                    "{ color: #0F172A; background: transparent; }"
                )
            else:
                self.setStyleSheet("")

    def _on_reconnect_clicked(self) -> None:
        self.controller.reconnect_camera()

    def _on_switch_to_admin_clicked(self) -> None:
        if self.controller.is_running:
            self.stop_kiosk()
        self.switch_to_admin.emit()

    def _on_intent_clicked(self, action: AttendanceAction) -> None:
        self.controller.request_attendance_intent(action)

    def _on_confirm_clicked(self) -> None:
        self.confirm_btn.setEnabled(False)
        self.controller.confirm_attendance_async()

    def _on_cancel_confirm_clicked(self) -> None:
        self.controller.cancel_pending_confirmation()

    def _on_feedback_timeout(self) -> None:
        self.controller.clear_feedback()

    def _on_frame_ready(self, payload: CameraFramePayload) -> None:
        self.camera_view.update_frame(payload)

    def _on_state_changed(self, state: KioskUIState) -> None:
        if state.state_version < self._last_state_version:
            return
        self._last_state_version = state.state_version
        self._apply_ui_state(state)

    def _on_worker_error(self, event: WorkerErrorEvent) -> None:
        is_camera_err = event.code in _CAMERA_ERROR_CODES
        self._update_warning_banner(
            camera_error=event if is_camera_err else None,
            backend_error=None if is_camera_err else event,
        )

    def _on_attendance_completed(self, feedback: AttendanceFeedback) -> None:
        if feedback.status != AttendanceFeedbackStatus.NONE:
            self._feedback_timer.start(self._feedback_duration_ms)

    # ------------------------------------------------------------------
    # State Rendering (100% Enum-Driven)
    # ------------------------------------------------------------------

    def _apply_ui_state(self, state: KioskUIState) -> None:
        running = state.camera_state in (CameraState.RUNNING, CameraState.STARTING, CameraState.RECONNECTING)
        self.camera_toggle_btn.setText("Tạm dừng" if running else "Bật camera")

        scene = describe_state(state)
        self.headline_label.setText(scene.headline)
        self.employee_label.setText(scene.detail)
        self.camera_view.set_scan(scene.arcs, scene.tone, scene.hint, scene.success)

        self._update_auto_fill_light(state.lighting_status)
        # Mỗi lúc chỉ hiện một lời nhắc: câu hướng dẫn cụ thể trước, nhãn trạng thái chung sau
        notice = format_lighting(state.lighting) if running else ""
        self.lighting_label.show_message(notice)
        if state.lighting_status != KioskLightingStatus.NORMAL and not notice:
            light_text, light_level = format_lighting_status(state.lighting_status)
            self.lighting_badge.set_status(light_text, level=light_level)
            self.lighting_badge.setVisible(True)
        else:
            self.lighting_badge.setVisible(False)

        self.manual_panel.setVisible(not state.auto_attendance)
        self.check_in_btn.setEnabled(state.can_check_in)
        self.check_out_btn.setEnabled(state.can_check_out)
        self._apply_confirmation(None if state.auto_attendance else state.pending_confirmation, state.is_submitting)
        self._update_warning_banner(state.camera_error, state.backend_error)

    def _apply_confirmation(
        self,
        pending: Optional[PendingConfirmation],
        is_submitting: bool,
    ) -> None:
        if pending is None:
            self.confirmation_panel.setVisible(False)
            self.intent_row.setVisible(True)
            self.confirm_employee_label.setText("")
            self.confirm_action_label.setText("")
            return

        self.confirm_employee_label.setText(f"{pending.full_name} ({pending.employee_id})")
        self.confirm_action_label.setText(f"{format_action_label(pending.action)}:")
        self.confirm_btn.setEnabled(not is_submitting)
        self.cancel_confirm_btn.setEnabled(not is_submitting)
        self.confirmation_panel.setVisible(True)
        self.intent_row.setVisible(False)

    def _update_warning_banner(
        self,
        camera_error: Optional[WorkerErrorEvent],
        backend_error: Optional[WorkerErrorEvent],
    ) -> None:
        active_event = camera_error or backend_error
        if active_event is None:
            self.warning_banner.setVisible(False)
            self.warning_label.setText("")
            self.reconnect_btn.setVisible(False)
            return

        self.warning_label.setText(format_worker_error(active_event)[0])
        self.reconnect_btn.setVisible(camera_error is not None)
        self.warning_banner.setVisible(True)
