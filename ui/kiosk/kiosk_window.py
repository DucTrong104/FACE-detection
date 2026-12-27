"""Attendance Kiosk window integrating CameraViewport, Liveness, Intent Controls, and Final Confirmation."""

from datetime import datetime
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QHideEvent, QShowEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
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
    LivenessPhase,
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
from ui.kiosk.presentation import (
    format_action_label,
    format_block_reason,
    format_feedback,
    format_lighting_status,
    format_liveness_instruction,
    format_session_status,
    format_worker_error,
)
from ui.theme.fonts import get_metric_font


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

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 18, 24, 18)
        layout.setSpacing(14)

        # --- Header ---
        header = QHBoxLayout()
        header.setSpacing(12)

        title = QLabel("Chấm công Khuôn mặt")
        title.setObjectName("HeadingLabel")
        header.addWidget(title)

        header.addStretch(1)

        self.clock_label = QLabel()
        self.clock_label.setObjectName("ClockLabel")
        self.clock_label.setFont(get_metric_font(14))
        header.addWidget(self.clock_label)

        self.fill_light_btn = QPushButton("Đèn trợ sáng màn hình")
        self.fill_light_btn.setCheckable(True)
        self.fill_light_btn.clicked.connect(self._on_fill_light_toggled)
        header.addWidget(self.fill_light_btn)

        self.camera_toggle_btn = QPushButton("Bắt đầu Camera")
        self.camera_toggle_btn.clicked.connect(self._on_camera_toggle_clicked)
        header.addWidget(self.camera_toggle_btn)

        self.admin_btn = QPushButton("Chế độ Quản trị")
        self.admin_btn.clicked.connect(self._on_switch_to_admin_clicked)
        header.addWidget(self.admin_btn)
        layout.addLayout(header)

        # --- Non-crashing Warning Banner (Camera / Qdrant / Backend faults) ---
        self.warning_banner = QFrame()
        self.warning_banner.setObjectName("WarningBanner")
        banner_layout = QHBoxLayout(self.warning_banner)
        banner_layout.setContentsMargins(14, 10, 14, 10)
        banner_layout.setSpacing(12)

        self.warning_label = QLabel("")
        self.warning_label.setWordWrap(True)
        banner_layout.addWidget(self.warning_label, 1)

        self.reconnect_btn = QPushButton("Kết nối lại Camera")
        self.reconnect_btn.clicked.connect(self._on_reconnect_clicked)
        self.reconnect_btn.setVisible(False)
        banner_layout.addWidget(self.reconnect_btn)

        self.warning_banner.setVisible(False)
        layout.addWidget(self.warning_banner)

        # --- Body ---
        body = QHBoxLayout()
        body.setSpacing(16)

        self.camera_view = CameraViewportWidget()
        self.camera_placeholder = self.camera_view  # Backward-compatible attribute alias
        body.addWidget(self.camera_view, 3)

        # --- Control & Feedback Panel ---
        side = QFrame()
        side.setObjectName("SurfaceCard")
        side.setMinimumWidth(340)
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(18, 18, 18, 18)
        side_layout.setSpacing(12)

        # 1. Recognition status & lighting guidance
        rec_header = QLabel("Trạng thái nhận diện")
        rec_header.setObjectName("MutedLabel")
        side_layout.addWidget(rec_header)
        self.recognition_badge = StatusBadge("Đang chờ camera", level="info")
        side_layout.addWidget(self.recognition_badge)

        self.lighting_badge = StatusBadge("Ánh sáng ổn định", level="success")
        self.lighting_badge.setWordWrap(True)
        self.lighting_badge.setVisible(False)
        side_layout.addWidget(self.lighting_badge)

        self.block_hint_label = QLabel("")
        self.block_hint_label.setObjectName("MutedLabel")
        self.block_hint_label.setWordWrap(True)
        self.block_hint_label.setVisible(False)
        side_layout.addWidget(self.block_hint_label)

        # 2. Employee info
        emp_header = QLabel("Thông tin nhân viên")
        emp_header.setObjectName("MutedLabel")
        side_layout.addWidget(emp_header)
        self.employee_label = QLabel("—")
        self.employee_label.setWordWrap(True)
        self.employee_label.setStyleSheet("font-size: 15px; font-weight: 600; background: transparent;")
        side_layout.addWidget(self.employee_label)

        # 3. Liveness challenge card
        self.liveness_card = QFrame()
        self.liveness_card.setObjectName("LivenessCard")
        self.liveness_card.setStyleSheet(
            "QFrame#LivenessCard { background-color: #111827; border: 1px solid #334155; border-radius: 8px; }"
        )
        liv_layout = QVBoxLayout(self.liveness_card)
        liv_layout.setContentsMargins(12, 10, 12, 10)
        liv_layout.setSpacing(6)

        liv_title_row = QHBoxLayout()
        liv_title = QLabel("Xác thực người thật (Liveness)")
        liv_title.setObjectName("MutedLabel")
        liv_title_row.addWidget(liv_title)
        liv_title_row.addStretch(1)
        self.liveness_countdown_label = QLabel("")
        self.liveness_countdown_label.setStyleSheet("font-weight: 600; color: #FBBF24; background: transparent;")
        liv_title_row.addWidget(self.liveness_countdown_label)
        liv_layout.addLayout(liv_title_row)

        self.liveness_badge = StatusBadge("Đứng vào vùng ưu tiên để bắt đầu xác thực", level="neutral")
        self.liveness_badge.setWordWrap(True)
        liv_layout.addWidget(self.liveness_badge)

        self.liveness_progress = QProgressBar()
        self.liveness_progress.setRange(0, 100)
        self.liveness_progress.setValue(0)
        self.liveness_progress.setTextVisible(False)
        self.liveness_progress.setFixedHeight(6)
        self.liveness_progress.setStyleSheet(
            "QProgressBar { background-color: #1E293B; border: none; border-radius: 3px; }"
            "QProgressBar::chunk { background-color: #38BDF8; border-radius: 3px; }"
        )
        liv_layout.addWidget(self.liveness_progress)
        side_layout.addWidget(self.liveness_card)

        # 4. Explicit CHECK_IN / CHECK_OUT intent buttons
        action_header = QLabel("Chọn thao tác chấm công")
        action_header.setObjectName("MutedLabel")
        side_layout.addWidget(action_header)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self.check_in_btn = QPushButton("Chấm công VÀO")
        self.check_in_btn.setProperty("variant", "primary")
        self.check_in_btn.setEnabled(False)
        self.check_in_btn.setStyleSheet(
            "QPushButton { background-color: #059669; border-color: #10B981; color: #FFFFFF; font-weight: 600; padding: 10px; }"
            "QPushButton:hover { background-color: #047857; }"
            "QPushButton:disabled { background-color: #1E293B; border-color: #334155; color: #64748B; }"
        )
        self.check_in_btn.clicked.connect(lambda: self._on_intent_clicked(AttendanceAction.CHECK_IN))
        btn_row.addWidget(self.check_in_btn)

        self.check_out_btn = QPushButton("Chấm công RA")
        self.check_out_btn.setEnabled(False)
        self.check_out_btn.setStyleSheet(
            "QPushButton { background-color: #2563EB; border-color: #3B82F6; color: #FFFFFF; font-weight: 600; padding: 10px; }"
            "QPushButton:hover { background-color: #1D4ED8; }"
            "QPushButton:disabled { background-color: #1E293B; border-color: #334155; color: #64748B; }"
        )
        self.check_out_btn.clicked.connect(lambda: self._on_intent_clicked(AttendanceAction.CHECK_OUT))
        btn_row.addWidget(self.check_out_btn)
        side_layout.addLayout(btn_row)

        # 5. Final Confirmation Panel (auto-dismissed immediately if tracking breaks)
        self.confirmation_panel = QFrame()
        self.confirmation_panel.setObjectName("ConfirmationPanel")
        self.confirmation_panel.setStyleSheet(
            "QFrame#ConfirmationPanel { background-color: #172554; border: 2px solid #3B82F6; border-radius: 10px; }"
        )
        confirm_layout = QVBoxLayout(self.confirmation_panel)
        confirm_layout.setContentsMargins(14, 12, 14, 12)
        confirm_layout.setSpacing(8)

        confirm_title = QLabel("XÁC NHẬN CHẤM CÔNG")
        confirm_title.setStyleSheet("color: #93C5FD; font-weight: 700; font-size: 13px; background: transparent;")
        confirm_layout.addWidget(confirm_title)

        self.confirm_employee_label = QLabel("")
        self.confirm_employee_label.setWordWrap(True)
        self.confirm_employee_label.setStyleSheet("color: #F8FAFC; font-weight: 600; font-size: 14px; background: transparent;")
        confirm_layout.addWidget(self.confirm_employee_label)

        self.confirm_action_label = QLabel("")
        self.confirm_action_label.setStyleSheet("color: #FDE68A; font-weight: 600; background: transparent;")
        confirm_layout.addWidget(self.confirm_action_label)

        confirm_btns = QHBoxLayout()
        confirm_btns.setSpacing(8)

        self.confirm_btn = QPushButton("Xác nhận")
        self.confirm_btn.setStyleSheet(
            "QPushButton { background-color: #10B981; border-color: #34D399; color: #052E16; font-weight: 700; padding: 8px 14px; }"
            "QPushButton:hover { background-color: #059669; color: #FFFFFF; }"
            "QPushButton:disabled { background-color: #334155; color: #94A3B8; }"
        )
        self.confirm_btn.clicked.connect(self._on_confirm_clicked)
        confirm_btns.addWidget(self.confirm_btn)

        self.cancel_confirm_btn = QPushButton("Hủy")
        self.cancel_confirm_btn.setStyleSheet(
            "QPushButton { background-color: #7F1D1D; border-color: #EF4444; color: #FEE2E2; font-weight: 600; padding: 8px 14px; }"
            "QPushButton:hover { background-color: #991B1B; }"
        )
        self.cancel_confirm_btn.clicked.connect(self._on_cancel_confirm_clicked)
        confirm_btns.addWidget(self.cancel_confirm_btn)

        confirm_layout.addLayout(confirm_btns)
        self.confirmation_panel.setVisible(False)
        side_layout.addWidget(self.confirmation_panel)

        # 6. Attendance result feedback
        res_header = QLabel("Kết quả chấm công")
        res_header.setObjectName("MutedLabel")
        side_layout.addWidget(res_header)
        self.result_badge = StatusBadge("Chưa có dữ liệu", level="neutral")
        side_layout.addWidget(self.result_badge)

        self.feedback_detail_label = QLabel("")
        self.feedback_detail_label.setObjectName("MutedLabel")
        self.feedback_detail_label.setWordWrap(True)
        side_layout.addWidget(self.feedback_detail_label)

        side_layout.addStretch(1)
        body.addWidget(side, 1)

        layout.addLayout(body, 1)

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
        self.clock_label.setText(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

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
                    "QWidget#KioskWindowRoot { background-color: #F8FAFC; }"
                    "QLabel#HeadingLabel, QLabel#ClockLabel { color: #0F172A; background: transparent; }"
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
        self._apply_feedback(feedback)
        if feedback.status != AttendanceFeedbackStatus.NONE:
            self._feedback_timer.start(self._feedback_duration_ms)

    # ------------------------------------------------------------------
    # State Rendering (100% Enum-Driven)
    # ------------------------------------------------------------------

    def _apply_ui_state(self, state: KioskUIState) -> None:
        self.camera_view.update_overlay(
            faces=state.faces,
            priority_zone=state.priority_zone,
            camera_state=state.camera_state,
            fps=state.fps,
        )

        # Camera toggle button label
        if state.camera_state in (CameraState.RUNNING, CameraState.STARTING, CameraState.RECONNECTING):
            self.camera_toggle_btn.setText("Tạm dừng Camera")
        else:
            self.camera_toggle_btn.setText("Bắt đầu Camera")

        # Recognition status badge
        rec_text, rec_level = format_session_status(
            camera_state=state.camera_state,
            session_state=state.session_state,
            liveness=state.liveness,
            require_liveness=state.require_liveness,
        )
        self.recognition_badge.set_status(rec_text, level=rec_level)

        # Lighting status & auto screen fill-light with hysteresis
        self._update_auto_fill_light(state.lighting_status)
        if state.lighting_status != KioskLightingStatus.NORMAL:
            light_text, light_level = format_lighting_status(state.lighting_status)
            self.lighting_badge.set_status(light_text, level=light_level)
            self.lighting_badge.setVisible(True)
        else:
            self.lighting_badge.setVisible(False)

        block_text = format_block_reason(state.block_reason, state.liveness, state.require_liveness)
        show_hint = bool(
            block_text
            and state.block_reason not in (
                AttendanceBlockReason.NONE,
                AttendanceBlockReason.NO_FACE_IN_ZONE,
                AttendanceBlockReason.CAMERA_NOT_READY,
                AttendanceBlockReason.LIVENESS_PENDING,
            )
        )
        self.block_hint_label.setText(block_text if show_hint else "")
        self.block_hint_label.setVisible(show_hint)

        # Selected employee info
        if state.selected_employee_id:
            pct = int(round(state.selected_similarity * 100.0))
            name = state.selected_full_name or state.selected_employee_id
            self.employee_label.setText(f"{name}\nMã NV: {state.selected_employee_id}  •  Độ khớp: {pct}%")
            self.employee_label.setStyleSheet(
                "font-size: 14px; font-weight: 600; color: #F8FAFC; background: transparent;"
            )
        else:
            self.employee_label.setText("—")
            self.employee_label.setStyleSheet(
                "font-size: 14px; font-weight: 500; color: #94A3B8; background: transparent;"
            )

        # Liveness challenge panel
        liv_text, liv_level = format_liveness_instruction(state.liveness, state.require_liveness)
        self.liveness_badge.set_status(liv_text, level=liv_level)
        if state.liveness.phase == LivenessPhase.CHALLENGE_ACTIVE and state.liveness.timeout_sec > 0:
            pct_rem = max(0, min(100, int(round((state.liveness.remaining_sec / state.liveness.timeout_sec) * 100.0))))
            self.liveness_progress.setValue(pct_rem)
            self.liveness_countdown_label.setText(f"{max(0, int(round(state.liveness.remaining_sec)))}s")
        elif state.liveness.phase == LivenessPhase.PASSED:
            self.liveness_progress.setValue(100)
            self.liveness_countdown_label.setText("OK")
        else:
            self.liveness_progress.setValue(0)
            self.liveness_countdown_label.setText("")

        # Explicit CHECK_IN / CHECK_OUT buttons
        self.check_in_btn.setEnabled(state.can_check_in)
        self.check_out_btn.setEnabled(state.can_check_out)

        # Final Confirmation panel
        self._apply_confirmation(state.pending_confirmation, state.is_submitting)

        # Warning banner
        self._update_warning_banner(state.camera_error, state.backend_error)

        # Attendance feedback
        self._apply_feedback(state.feedback)

    def _apply_confirmation(
        self,
        pending: Optional[PendingConfirmation],
        is_submitting: bool,
    ) -> None:
        if pending is None:
            self.confirmation_panel.setVisible(False)
            self.confirm_employee_label.setText("")
            self.confirm_action_label.setText("")
            return

        self.confirm_employee_label.setText(f"{pending.full_name} ({pending.employee_id})")
        self.confirm_action_label.setText(f"Thao tác: {format_action_label(pending.action)}")
        self.confirm_btn.setEnabled(not is_submitting)
        self.cancel_confirm_btn.setEnabled(not is_submitting)
        self.confirmation_panel.setVisible(True)

    def _apply_feedback(self, feedback: AttendanceFeedback) -> None:
        badge_text, badge_level, detail_text = format_feedback(feedback)
        self.result_badge.set_status(badge_text, level=badge_level)
        self.feedback_detail_label.setText(detail_text)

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

        msg, severity = format_worker_error(active_event)
        if severity == "danger":
            bg, border, fg = "#7F1D1D", "#EF4444", "#FEE2E2"
        else:
            bg, border, fg = "#78350F", "#F59E0B", "#FEF3C7"

        self.warning_banner.setStyleSheet(
            f"QFrame#WarningBanner {{ background-color: {bg}; border: 1px solid {border}; border-radius: 8px; }}"
        )
        self.warning_label.setStyleSheet(f"color: {fg}; font-weight: 600; background: transparent;")
        self.warning_label.setText(msg)
        self.reconnect_btn.setVisible(camera_error is not None)
        self.warning_banner.setVisible(True)
