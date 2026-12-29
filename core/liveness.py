"""
OLPAI v1.2.0 — Experimental Basic Anti-Spoofing (Challenge-Response Liveness).

Sử dụng 5-point landmarks của SCRFD (mắt trái, mắt phải, mũi, khóe miệng)
và kích thước bounding box để kiểm tra phản hồi chuyển động đơn giản:
  - turn_left   : Quay đầu sang trái
  - turn_right  : Quay đầu sang phải
  - move_closer : Tiến sát camera hơn (không còn được chọn ngẫu nhiên)

Để video quay sẵn khó vượt qua:
  - phải nhìn thẳng trước, rồi làm đúng `required_steps` hướng ngẫu nhiên, giữa các bước nhìn thẳng lại
  - giữ mặt ở SAI hướng là thất bại; sai nhiều lần thì bị khóa tạm
  - quay nghiêng quá không nhận ra danh tính thì vẫn tính bước, nhưng chỉ đạt khi nhìn thẳng và nhận ra lại
  - kết hợp điểm người thật từ MiniFASNet (core/antispoof.py) khi có model

Lưu ý: Camera RGB thường không thay thế được cảm biến chiều sâu/hồng ngoại.
"""

import random
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict, Optional, Tuple

import numpy as np


class ChallengeType(str, Enum):
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    MOVE_CLOSER = "move_closer"


CHALLENGE_PROMPTS = {
    ChallengeType.TURN_LEFT: "Xác thực: Quay đầu sang TRÁI",
    ChallengeType.TURN_RIGHT: "Xác thực: Quay đầu sang PHẢI",
    ChallengeType.MOVE_CLOSER: "Xác thực: Tiến SÁT camera hơn",
}


@dataclass
class LivenessState:
    challenge: ChallengeType
    prompt: str
    passed: bool = False
    timed_out: bool = False
    remaining_sec: float = 0.0
    step: int = 1
    total_steps: int = 1
    spoof_suspected: bool = False
    locked: bool = False
    wrong_turn: bool = False
    too_dark: bool = False
    low_light: bool = False
    turn_progress: float = 0.0  # 0..1, đã quay được bao nhiêu so với ngưỡng của bước hiện tại
    completed: Tuple[ChallengeType, ...] = ()


class LivenessChallenge:
    """Quản lý một phiên thử thách liveness theo từng nhân viên."""

    # Mặt được coi là nhìn thẳng khi mũi lệch ít hơn mức này.
    CENTER_YAW = 0.10
    # Nới rất nhẹ ngưỡng nhìn thẳng khi thiếu sáng (nhiễu landmark cao hơn)
    LOW_LIGHT_CENTER_YAW = 0.13
    # Tư thế nghiêng nhẹ tự nhiên (camera đặt lệch) được nhận là 'thẳng' nếu giữ yên đủ lâu.
    NATURAL_YAW = 0.22
    NATURAL_HOLD_SEC = 2.0
    STEADY_YAW = 0.05
    # Chỉ tính quay sai khi lệch rõ và giữ đủ lâu, sau thời gian để người dùng đọc hướng dẫn.
    WRONG_YAW = 0.15
    WRONG_HOLD_SEC = 0.3
    LOW_LIGHT_WRONG_HOLD_SEC = 0.45
    REACTION_SEC = 0.5
    # Số điểm người thật (chỉ lấy lúc nhìn thẳng) cần có và số điểm gần nhất được lấy trung bình.
    MIN_REAL_SCORES = 3
    SCORE_WINDOW = 5
    # Giới hạn an toàn khi điều chỉnh ngưỡng MiniFASNet trong điều kiện thiếu sáng (không hạ quá mức này).
    LOW_LIGHT_MAX_REAL_DROP = 0.12
    LOW_LIGHT_MIN_REAL_FLOOR = 0.32
    # Hysteresis nhẹ để trạng thái đã vượt qua không bị nhấp nháy quanh biên ngưỡng; đổi sang ảnh vẫn hủy ngay.
    PASS_HYSTERESIS = 0.05
    # Thời gian tối thiểu để quay mặt lại giữa hai bước khi FPS thấp.
    MIN_RETURN_CENTER_SEC = 5.0

    # Giữ thông báo thất bại đủ lâu để người dùng kịp đọc trước khi ra thử thách mới.
    FAILURE_NOTICE_SEC = 1.2

    ACTIVE_CHALLENGES = (ChallengeType.TURN_LEFT, ChallengeType.TURN_RIGHT)

    def __init__(
        self,
        timeout_sec: float = 8.0,
        mirrored_input: bool = False,
        yaw_threshold: float = 0.14,
        required_steps: int = 1,
        real_score_threshold: float = 0.5,
        max_wrong_turns: int = 3,
        lock_seconds: float = 15.0,
    ):
        self.timeout_sec = timeout_sec
        self.mirrored_input = mirrored_input
        self.yaw_threshold = yaw_threshold
        self.required_steps = max(1, int(required_steps))
        self.real_score_threshold = float(real_score_threshold)
        self.max_wrong_turns = max(1, int(max_wrong_turns))
        self.lock_seconds = float(lock_seconds)
        # Bộ đếm sai hướng sống qua reset(), để bước ra bước vào khung hình không xóa được.
        self._wrong_turns: Dict[str, int] = {}
        self._locked_until: Dict[str, float] = {}
        self._failure_notice: Optional[Tuple[str, float, LivenessState]] = None
        self.reset()

    def reset(self) -> None:
        """Reset toàn bộ trạng thái thử thách (trừ bộ đếm sai hướng/khóa tạm)."""
        self.employee_id: Optional[str] = None
        self.challenge: Optional[ChallengeType] = None
        self.start_time: Optional[float] = None
        self.initial_face_h: Optional[float] = None
        self.initial_yaw: Optional[float] = None
        self.passed: bool = False
        self._steps_done: int = 0
        self._completed: Tuple[ChallengeType, ...] = ()
        self._turn_progress: float = 0.0
        self._await_center: bool = False
        self._steady_yaw: Optional[float] = None
        self._steady_since: float = 0.0
        self._wrong_since: Optional[float] = None
        self._wrong_frames: int = 0
        self._yaw_history: Deque[float] = deque(maxlen=3)
        self._smoothed_yaw: Optional[float] = None
        self._real_scores: Deque[float] = deque(maxlen=self.SCORE_WINDOW)
        self._has_passive_scores: bool = False

    def start(self, employee_id: str, face_h: float, now: Optional[float] = None) -> ChallengeType:
        """Bắt đầu một thử thách ngẫu nhiên mới (chỉ quay trái/phải, bỏ tiến sát)."""
        self.employee_id = employee_id
        self.challenge = random.choice(list(self.ACTIVE_CHALLENGES))
        self.start_time = now if now is not None else time.time()
        self.initial_face_h = float(face_h)
        self.initial_yaw = None
        self.passed = False
        self._steps_done = 0
        self._completed = ()
        self._turn_progress = 0.0
        self._await_center = True
        self._steady_yaw = None
        self._wrong_since = None
        self._wrong_frames = 0
        self._yaw_history.clear()
        self._smoothed_yaw = None
        self._real_scores.clear()
        self._has_passive_scores = False
        return self.challenge

    @staticmethod
    def _compute_yaw_ratio(landmarks: np.ndarray) -> Optional[float]:
        """Tính tỷ lệ lệch ngang của mũi so với trung điểm hai mắt."""
        # SCRFD 5-point landmarks: [0]=mắt trái ảnh, [1]=mắt phải ảnh, [2]=mũi
        left_eye_x = float(landmarks[0][0])
        right_eye_x = float(landmarks[1][0])
        nose_x = float(landmarks[2][0])

        eye_dist = abs(right_eye_x - left_eye_x)
        if eye_dist < 1e-3:
            return None

        eye_center_x = (left_eye_x + right_eye_x) / 2.0
        return (nose_x - eye_center_x) / eye_dist

    def _state(self, prompt: str, **kwargs) -> LivenessState:
        return LivenessState(
            challenge=self.challenge,
            prompt=prompt,
            step=min(self._steps_done + 1, self.required_steps),
            total_steps=self.required_steps,
            turn_progress=self._turn_progress,
            completed=self._completed,
            **kwargs,
        )

    @property
    def waiting_for_center(self) -> bool:
        """Đang chờ người dùng nhìn thẳng (giữa hai bước, hoặc để đo đủ điểm người thật)."""
        return self._await_center or (self._steps_done >= self.required_steps and not self.passed)

    @property
    def in_progress(self) -> bool:
        """Đã bắt đầu với một nhân viên và chưa đạt."""
        return self.employee_id is not None and not self.passed

    def _real_score_mean(self) -> Optional[float]:
        if len(self._real_scores) < self.MIN_REAL_SCORES:
            return None
        return float(np.mean(self._real_scores))

    @staticmethod
    def _normalize_lighting(lighting_condition: Optional[object]) -> str:
        if lighting_condition is None:
            return "normal"
        val = getattr(lighting_condition, "value", lighting_condition)
        return str(val).strip().lower() or "normal"

    def _smooth_yaw(self, raw_yaw: Optional[float], low_light: bool) -> Optional[float]:
        """Lọc nhiễu landmark theo thời gian (EMA nhẹ) khi ánh sáng yếu mà không ăn mất cú quay đầu ở FPS thấp."""
        if raw_yaw is None:
            return None
        if not low_light:
            self._yaw_history.clear()
            self._smoothed_yaw = raw_yaw
            return raw_yaw
        self._yaw_history.append(raw_yaw)
        if self._smoothed_yaw is None:
            self._smoothed_yaw = raw_yaw
        else:
            self._smoothed_yaw = 0.72 * raw_yaw + 0.28 * self._smoothed_yaw
        return self._smoothed_yaw

    def _effective_real_threshold(self, low_light: bool, roi_luma: Optional[float]) -> float:
        """Ngưỡng điểm người thật: giữ nguyên khi đủ sáng, chỉ nới có giới hạn an toàn khi thiếu sáng."""
        base = self.real_score_threshold
        if not low_light:
            return base
        luma = 45.0 if roi_luma is None else float(roi_luma)
        ratio = float(np.clip((68.0 - luma) / (68.0 - 20.0), 0.0, 1.0))
        drop = self.LOW_LIGHT_MAX_REAL_DROP * ratio
        floor = min(base, max(self.LOW_LIGHT_MIN_REAL_FLOOR, base - self.LOW_LIGHT_MAX_REAL_DROP))
        return max(floor, base - drop)

    def update(
        self,
        employee_id: Optional[str],
        landmarks: Optional[np.ndarray],
        bbox: Optional[np.ndarray],
        frame_h: int,
        now: Optional[float] = None,
        real_score: Optional[float] = None,
        identity_confirmed: bool = True,
        lighting_condition: Optional[object] = None,
        roi_luma: Optional[float] = None,
        spoof_reason: Optional[str] = None,
    ) -> Optional[LivenessState]:
        """
        Cập nhật trạng thái thử thách dựa trên landmarks (5x2) và bbox [x1,y1,x2,y2].
        `real_score` là xác suất người thật từ AntiSpoofDetector (None nếu không có model).
        `identity_confirmed=False` khi khung hình này chỉ bám theo vị trí mặt, chưa nhận ra danh tính.
        `lighting_condition` / `roi_luma` cho biết trạng thái ánh sáng (normal/low_light/too_dark/blurry/glare).
        Trả về None nếu không có khuôn mặt nhận diện được.
        """
        if employee_id is None or landmarks is None or bbox is None:
            self.reset()
            return None

        cur_time = now if now is not None else time.time()
        face_h = float(bbox[3] - bbox[1])
        light_str = self._normalize_lighting(lighting_condition)
        is_too_dark = light_str == "too_dark"
        is_low_light = light_str in ("low_light", "blurry")

        if self.employee_id != employee_id or self.challenge is None or self.start_time is None:
            self.start(employee_id, face_h, now=cur_time)

        if self._failure_notice is not None:
            failed_id, notice_until, failed_state = self._failure_notice
            if failed_id == employee_id and cur_time < notice_until:
                self.reset()
                return failed_state
            self._failure_notice = None

        lock_left = self._locked_until.get(employee_id, 0.0) - cur_time
        if lock_left > 0:
            state = self._state(
                f"Quay sai hướng nhiều lần. Thử lại sau {int(np.ceil(lock_left))}s",
                locked=True,
                remaining_sec=lock_left,
            )
            self.reset()
            return state

        if spoof_reason:
            self.passed = False
            self._real_scores.append(0.0)
            self._has_passive_scores = True
            return self._state(
                f"Phát hiện thiết bị ({spoof_reason}). Vui lòng bỏ ra khỏi camera.",
                spoof_suspected=True,
                remaining_sec=self.timeout_sec,
            )

        # Bóng tối hoàn toàn: KHÔNG cho vượt qua liveness và không phạt quay sai hướng
        if is_too_dark:
            self.passed = False
            self._wrong_since = None
            self._wrong_frames = 0
            elapsed_dark = max(0.0, cur_time - self.start_time) if self.start_time is not None else 0.0
            rem_dark = max(0.0, self.timeout_sec - elapsed_dark)
            return self._state(
                "Quá tối để xác thực khuôn mặt — vui lòng bật thêm đèn",
                passed=False,
                too_dark=True,
                low_light=True,
                remaining_sec=rem_dark,
            )

        raw_yaw = self._compute_yaw_ratio(landmarks)
        yaw = self._smooth_yaw(raw_yaw, is_low_light)
        centered = self._is_centered(yaw, cur_time, low_light=is_low_light)
        # MiniFASNet chỉ đáng tin khi mặt nhìn gần thẳng nên bỏ qua điểm lúc đang quay đầu
        if real_score is not None:
            self._has_passive_scores = True
            if centered:
                self._real_scores.append(float(real_score))

        if self._steps_done >= self.required_steps:
            return self._finish(
                identity_confirmed=identity_confirmed,
                low_light=is_low_light,
                roi_luma=roi_luma,
            )

        if self._await_center and self._steps_done == 0:
            if not centered:
                return self._state(
                    "Hãy nhìn thẳng vào camera",
                    remaining_sec=self.timeout_sec,
                    low_light=is_low_light,
                )
            self._await_center = False
            self.start_time = cur_time
            self.initial_yaw = yaw

        elapsed = cur_time - self.start_time
        remaining = max(0.0, self.timeout_sec - elapsed)

        if elapsed > self.timeout_sec:
            return self._fail("Hết thời gian xác thực! Vui lòng thử lại.", cur_time)

        if self._await_center:
            if not centered:
                return self._state(
                    "Tốt! Hãy nhìn thẳng lại",
                    remaining_sec=remaining,
                    low_light=is_low_light,
                )
            self._await_center = False
            self.challenge = random.choice(list(self.ACTIVE_CHALLENGES))
            self.start_time = cur_time
            self._wrong_since = None
            self._wrong_frames = 0
            remaining = self.timeout_sec

        if yaw is not None and self.initial_yaw is not None:
            turned = self._target_sign(self.challenge) * (yaw - self.initial_yaw) / self.yaw_threshold
            self._turn_progress = float(np.clip(turned, 0.0, 1.0))

        if self._turned_wrong_way(yaw, cur_time, low_light=is_low_light):
            wrong = self._wrong_turns.get(employee_id, 0) + 1
            if wrong >= self.max_wrong_turns:
                self._locked_until[employee_id] = cur_time + self.lock_seconds
                wrong = 0
            self._wrong_turns[employee_id] = wrong
            return self._fail("Quay ngược hướng! Vui lòng thử lại.", cur_time, wrong_turn=True)

        if self._check_completion(self.challenge, landmarks, face_h, frame_h, yaw_ratio=yaw):
            self._steps_done += 1
            self._completed += (self.challenge,)
            self._turn_progress = 0.0
            if self._steps_done >= self.required_steps:
                return self._finish(
                    remaining,
                    identity_confirmed,
                    low_light=is_low_light,
                    roi_luma=roi_luma,
                )
            self._await_center = True
            # Bảo đảm đủ thời gian quay mặt lại giữa 2 bước khi FPS thấp
            min_buf = min(self.timeout_sec, self.MIN_RETURN_CENTER_SEC)
            if remaining < min_buf:
                self.start_time = cur_time - max(0.0, self.timeout_sec - min_buf)
                remaining = min_buf
            return self._state(
                "Tốt! Hãy nhìn thẳng lại",
                remaining_sec=remaining,
                low_light=is_low_light,
            )

        return self._state(
            f"{CHALLENGE_PROMPTS[self.challenge]} ({int(np.ceil(remaining))}s)",
            remaining_sec=remaining,
            low_light=is_low_light,
        )

    def _fail(self, prompt: str, now: float, wrong_turn: bool = False) -> LivenessState:
        state = self._state(prompt, timed_out=True, wrong_turn=wrong_turn)
        self._failure_notice = (str(self.employee_id), now + self.FAILURE_NOTICE_SEC, state)
        self.reset()
        return state

    def _finish(
        self,
        remaining: float = 0.0,
        identity_confirmed: bool = True,
        low_light: bool = False,
        roi_luma: Optional[float] = None,
    ) -> LivenessState:
        """Đã làm đúng các bước quay đầu: chốt kết quả cùng với điểm người thật."""
        was_passed = self.passed
        self.passed = False
        if not identity_confirmed:
            return self._state("Tốt! Hãy nhìn thẳng lại", low_light=low_light)
        if self._has_passive_scores:
            mean = self._real_score_mean()
            if mean is None:
                return self._state("Hãy nhìn thẳng vào camera", low_light=low_light)
            thresh = self._effective_real_threshold(low_light=low_light, roi_luma=roi_luma)
            if was_passed:
                hyst_floor = 0.25 if thresh >= 0.30 else 0.0
                check_thresh = max(hyst_floor, thresh - self.PASS_HYSTERESIS)
            else:
                check_thresh = thresh
            if mean < check_thresh:
                return self._state(
                    "Nghi ngờ ảnh hoặc màn hình. Hãy nhìn thẳng, nơi đủ sáng.",
                    spoof_suspected=True,
                    low_light=low_light,
                )
        self.passed = True
        if self.employee_id is not None:
            self._wrong_turns.pop(self.employee_id, None)
        return self._state(
            "Xác thực người thật thành công!",
            passed=True,
            remaining_sec=remaining,
            low_light=low_light,
        )

    def _is_centered(self, yaw: Optional[float], now: float, low_light: bool = False) -> bool:
        if yaw is None:
            self._steady_yaw = None
            return False
        center_tol = self.LOW_LIGHT_CENTER_YAW if low_light else self.CENTER_YAW
        if self.initial_yaw is not None:
            return abs(yaw - self.initial_yaw) < center_tol
        if abs(yaw) < center_tol:
            return True
        if self._steady_yaw is None or abs(yaw - self._steady_yaw) > self.STEADY_YAW:
            self._steady_yaw = yaw
            self._steady_since = now
        return abs(yaw) < self.NATURAL_YAW and now - self._steady_since >= self.NATURAL_HOLD_SEC

    def _turned_wrong_way(self, yaw: Optional[float], now: float, low_light: bool = False) -> bool:
        if yaw is None or self.initial_yaw is None or self.challenge not in self.ACTIVE_CHALLENGES:
            return False
        if self._target_sign(self.challenge) * (yaw - self.initial_yaw) > -self.WRONG_YAW:
            self._wrong_since = None
            self._wrong_frames = 0
            return False
        self._wrong_frames += 1
        if self._wrong_since is None:
            self._wrong_since = now
        hold_sec = self.LOW_LIGHT_WRONG_HOLD_SEC if low_light else self.WRONG_HOLD_SEC
        min_frames = 2 if low_light else 1
        return (
            self._wrong_frames >= min_frames
            and now - self._wrong_since >= hold_sec
            and self.start_time is not None
            and now - self.start_time >= self.REACTION_SEC
        )

    def _target_sign(self, challenge: ChallengeType) -> float:
        # Khi ảnh đầu vào KHÔNG lật (raw camera):
        #   - Quay sang TRÁI của người dùng -> mũi lệch sang PHẢI ảnh (yaw_ratio > 0)
        #   - Quay sang PHẢI của người dùng -> mũi lệch sang TRÁI ảnh (yaw_ratio < 0)
        # Khi ảnh đầu vào ĐÃ lật gương (mirrored_input=True), dấu ngược lại.
        base_sign = 1.0 if challenge == ChallengeType.TURN_LEFT else -1.0
        return -base_sign if self.mirrored_input else base_sign

    def _check_completion(
        self,
        challenge: ChallengeType,
        landmarks: np.ndarray,
        face_h: float,
        frame_h: int,
        yaw_ratio: Optional[float] = None,
    ) -> bool:
        """Kiểm tra điều kiện hoàn thành thử thách từ 5-point landmarks / kích thước mặt."""
        if yaw_ratio is None:
            yaw_ratio = self._compute_yaw_ratio(landmarks)
        if yaw_ratio is None:
            return False

        if challenge in (ChallengeType.TURN_LEFT, ChallengeType.TURN_RIGHT):
            neutral = self.initial_yaw if self.initial_yaw is not None else yaw_ratio
            return self._target_sign(challenge) * (yaw_ratio - neutral) >= self.yaw_threshold

        if challenge == ChallengeType.MOVE_CLOSER:
            base_h = self.initial_face_h or face_h
            return base_h > 0 and (face_h / base_h) >= 1.20

        return False
