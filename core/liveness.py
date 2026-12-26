"""
OLPAI v1.2.0 — Experimental Basic Anti-Spoofing (Challenge-Response Liveness).

Sử dụng 5-point landmarks của SCRFD (mắt trái, mắt phải, mũi, khóe miệng)
và kích thước bounding box để kiểm tra phản hồi chuyển động đơn giản:
  - turn_left   : Quay đầu sang trái
  - turn_right  : Quay đầu sang phải
  - move_closer : Tiến sát camera hơn (không còn được chọn ngẫu nhiên)

Để video quay sẵn khó vượt qua:
  - phải làm đúng `required_steps` hướng ngẫu nhiên liên tiếp, giữa các bước phải nhìn thẳng lại
  - quay SAI hướng là thất bại ngay; sai nhiều lần thì bị khóa tạm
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


class LivenessChallenge:
    """Quản lý một phiên thử thách liveness theo từng nhân viên."""

    # Mặt được coi là nhìn thẳng khi mũi lệch ít hơn mức này.
    CENTER_YAW = 0.10
    # Số điểm người thật (chỉ lấy lúc nhìn thẳng) cần có và số điểm gần nhất được lấy trung bình.
    MIN_REAL_SCORES = 3
    SCORE_WINDOW = 5

    # Giữ thông báo thất bại đủ lâu để người dùng kịp đọc trước khi ra thử thách mới.
    FAILURE_NOTICE_SEC = 1.2

    ACTIVE_CHALLENGES = (ChallengeType.TURN_LEFT, ChallengeType.TURN_RIGHT)

    def __init__(
        self,
        timeout_sec: float = 8.0,
        mirrored_input: bool = False,
        yaw_threshold: float = 0.14,
        min_yaw_delta: float = 0.04,
        required_steps: int = 1,
        real_score_threshold: float = 0.5,
        max_wrong_turns: int = 3,
        lock_seconds: float = 15.0,
    ):
        self.timeout_sec = timeout_sec
        self.mirrored_input = mirrored_input
        self.yaw_threshold = yaw_threshold
        self.min_yaw_delta = min_yaw_delta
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
        self._await_center: bool = False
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
        self._await_center = False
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
            **kwargs,
        )

    @property
    def waiting_for_center(self) -> bool:
        """Đang chờ người dùng nhìn thẳng (giữa hai bước, hoặc để đo đủ điểm người thật)."""
        return self._await_center or (self._steps_done >= self.required_steps and not self.passed)

    def _real_score_mean(self) -> Optional[float]:
        if len(self._real_scores) < self.MIN_REAL_SCORES:
            return None
        return float(np.mean(self._real_scores))

    def update(
        self,
        employee_id: Optional[str],
        landmarks: Optional[np.ndarray],
        bbox: Optional[np.ndarray],
        frame_h: int,
        now: Optional[float] = None,
        real_score: Optional[float] = None,
    ) -> Optional[LivenessState]:
        """
        Cập nhật trạng thái thử thách dựa trên landmarks (5x2) và bbox [x1,y1,x2,y2].
        `real_score` là xác suất người thật từ AntiSpoofDetector (None nếu không có model).
        Trả về None nếu không có khuôn mặt nhận diện được.
        """
        if employee_id is None or landmarks is None or bbox is None:
            self.reset()
            return None

        cur_time = now if now is not None else time.time()
        face_h = float(bbox[3] - bbox[1])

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

        yaw = self._compute_yaw_ratio(landmarks)
        centered = yaw is not None and abs(yaw) < self.CENTER_YAW
        if self.initial_yaw is None and yaw is not None:
            self.initial_yaw = yaw
        # MiniFASNet chỉ đáng tin khi mặt nhìn gần thẳng nên bỏ qua điểm lúc đang quay đầu
        if real_score is not None:
            self._has_passive_scores = True
            if centered:
                self._real_scores.append(float(real_score))

        if self._steps_done >= self.required_steps:
            return self._finish()

        elapsed = cur_time - self.start_time
        remaining = max(0.0, self.timeout_sec - elapsed)

        if elapsed > self.timeout_sec:
            return self._fail("Hết thời gian xác thực! Vui lòng thử lại.", cur_time)

        if self._await_center:
            if not centered:
                return self._state("Tốt! Hãy nhìn thẳng lại", remaining_sec=remaining)
            self._await_center = False
            self.challenge = random.choice(list(self.ACTIVE_CHALLENGES))
            self.start_time = cur_time
            self.initial_yaw = yaw
            remaining = self.timeout_sec

        if self._turned_wrong_way(yaw):
            wrong = self._wrong_turns.get(employee_id, 0) + 1
            if wrong >= self.max_wrong_turns:
                self._locked_until[employee_id] = cur_time + self.lock_seconds
                wrong = 0
            self._wrong_turns[employee_id] = wrong
            return self._fail("Quay sai hướng! Vui lòng thử lại.", cur_time)

        if self._check_completion(self.challenge, landmarks, face_h, frame_h):
            self._steps_done += 1
            if self._steps_done >= self.required_steps:
                return self._finish(remaining)
            self._await_center = True
            return self._state("Tốt! Hãy nhìn thẳng lại", remaining_sec=remaining)

        return self._state(
            f"{CHALLENGE_PROMPTS[self.challenge]} ({int(np.ceil(remaining))}s)",
            remaining_sec=remaining,
        )

    def _fail(self, prompt: str, now: float) -> LivenessState:
        state = self._state(prompt, timed_out=True)
        self._failure_notice = (str(self.employee_id), now + self.FAILURE_NOTICE_SEC, state)
        self.reset()
        return state

    def _finish(self, remaining: float = 0.0) -> LivenessState:
        """Đã làm đúng các bước quay đầu: chốt kết quả cùng với điểm người thật."""
        self.passed = False
        if self._has_passive_scores:
            mean = self._real_score_mean()
            if mean is None:
                return self._state("Hãy nhìn thẳng vào camera")
            if mean < self.real_score_threshold:
                return self._state(
                    "Nghi ngờ ảnh hoặc màn hình. Hãy nhìn thẳng, nơi đủ sáng.", spoof_suspected=True
                )
        self.passed = True
        if self.employee_id is not None:
            self._wrong_turns.pop(self.employee_id, None)
        return self._state("Xác thực người thật thành công!", passed=True, remaining_sec=remaining)

    def _turned_wrong_way(self, yaw: Optional[float]) -> bool:
        if yaw is None or self.initial_yaw is None or self.challenge not in self.ACTIVE_CHALLENGES:
            return False
        sign = self._target_sign(self.challenge)
        return sign * yaw <= -self.yaw_threshold and sign * (self.initial_yaw - yaw) >= self.min_yaw_delta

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
    ) -> bool:
        """Kiểm tra điều kiện hoàn thành thử thách từ 5-point landmarks / kích thước mặt."""
        yaw_ratio = self._compute_yaw_ratio(landmarks)
        if yaw_ratio is None:
            return False

        if challenge in (ChallengeType.TURN_LEFT, ChallengeType.TURN_RIGHT):
            target_sign = self._target_sign(challenge)
            signed_yaw = target_sign * yaw_ratio
            signed_init = target_sign * (self.initial_yaw if self.initial_yaw is not None else yaw_ratio)
            return signed_yaw >= self.yaw_threshold and (signed_yaw - signed_init) >= self.min_yaw_delta

        if challenge == ChallengeType.MOVE_CLOSER:
            base_h = self.initial_face_h or face_h
            return base_h > 0 and (face_h / base_h) >= 1.20

        return False
