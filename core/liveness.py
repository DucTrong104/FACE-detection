"""
OLPAI v1.2.0 — Experimental Basic Anti-Spoofing (Challenge-Response Liveness).

Sử dụng 5-point landmarks của SCRFD (mắt trái, mắt phải, mũi, khóe miệng)
và kích thước bounding box để kiểm tra phản hồi chuyển động đơn giản:
  - turn_left   : Quay đầu sang trái
  - turn_right  : Quay đầu sang phải
  - move_closer : Tiến sát camera hơn

Lưu ý: Đây là cơ chế thử nghiệm mức cơ bản cho đồ án, không thay thế được
các mô hình chống giả mạo chuyên sâu (3D depth, IR, passive anti-spoofing).
"""

import random
import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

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


class LivenessChallenge:
    """Quản lý một phiên thử thách liveness theo từng nhân viên."""

    ACTIVE_CHALLENGES = (ChallengeType.TURN_LEFT, ChallengeType.TURN_RIGHT)

    def __init__(
        self,
        timeout_sec: float = 8.0,
        mirrored_input: bool = False,
        yaw_threshold: float = 0.14,
        min_yaw_delta: float = 0.04,
    ):
        self.timeout_sec = timeout_sec
        self.mirrored_input = mirrored_input
        self.yaw_threshold = yaw_threshold
        self.min_yaw_delta = min_yaw_delta
        self.employee_id: Optional[str] = None
        self.challenge: Optional[ChallengeType] = None
        self.start_time: Optional[float] = None
        self.initial_face_h: Optional[float] = None
        self.initial_yaw: Optional[float] = None
        self.passed: bool = False

    def reset(self) -> None:
        """Reset toàn bộ trạng thái thử thách."""
        self.employee_id = None
        self.challenge = None
        self.start_time = None
        self.initial_face_h = None
        self.initial_yaw = None
        self.passed = False

    def start(self, employee_id: str, face_h: float, now: Optional[float] = None) -> ChallengeType:
        """Bắt đầu một thử thách ngẫu nhiên mới (chỉ quay trái/phải, bỏ tiến sát)."""
        self.employee_id = employee_id
        self.challenge = random.choice(list(self.ACTIVE_CHALLENGES))
        self.start_time = now if now is not None else time.time()
        self.initial_face_h = float(face_h)
        self.initial_yaw = None
        self.passed = False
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

    def update(
        self,
        employee_id: Optional[str],
        landmarks: Optional[np.ndarray],
        bbox: Optional[np.ndarray],
        frame_h: int,
        now: Optional[float] = None,
    ) -> Optional[LivenessState]:
        """
        Cập nhật trạng thái thử thách dựa trên landmarks (5x2) và bbox [x1,y1,x2,y2].
        Trả về None nếu không có khuôn mặt nhận diện được.
        """
        if employee_id is None or landmarks is None or bbox is None:
            self.reset()
            return None

        cur_time = now if now is not None else time.time()
        face_h = float(bbox[3] - bbox[1])

        if self.employee_id != employee_id or self.challenge is None or self.start_time is None:
            self.start(employee_id, face_h, now=cur_time)

        if self.initial_yaw is None:
            init_yaw = self._compute_yaw_ratio(landmarks)
            if init_yaw is not None:
                self.initial_yaw = init_yaw

        if self.passed:
            return LivenessState(
                challenge=self.challenge,
                prompt="Xác thực người thật thành công!",
                passed=True,
                timed_out=False,
                remaining_sec=0.0,
            )

        elapsed = cur_time - self.start_time
        remaining = max(0.0, self.timeout_sec - elapsed)

        if elapsed > self.timeout_sec:
            expired_challenge = self.challenge
            self.reset()
            return LivenessState(
                challenge=expired_challenge,
                prompt="Hết thời gian xác thực! Vui lòng thử lại.",
                passed=False,
                timed_out=True,
                remaining_sec=0.0,
            )

        if self._check_completion(self.challenge, landmarks, face_h, frame_h):
            self.passed = True
            return LivenessState(
                challenge=self.challenge,
                prompt="Xác thực người thật thành công!",
                passed=True,
                timed_out=False,
                remaining_sec=remaining,
            )

        return LivenessState(
            challenge=self.challenge,
            prompt=f"{CHALLENGE_PROMPTS[self.challenge]} ({int(np.ceil(remaining))}s)",
            passed=False,
            timed_out=False,
            remaining_sec=remaining,
        )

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

        # Khi ảnh đầu vào KHÔNG lật (raw camera):
        #   - Quay sang TRÁI của người dùng -> mũi lệch sang PHẢI ảnh (yaw_ratio > 0)
        #   - Quay sang PHẢI của người dùng -> mũi lệch sang TRÁI ảnh (yaw_ratio < 0)
        # Khi ảnh đầu vào ĐÃ lật gương (mirrored_input=True), dấu ngược lại.
        if challenge in (ChallengeType.TURN_LEFT, ChallengeType.TURN_RIGHT):
            base_sign = 1.0 if challenge == ChallengeType.TURN_LEFT else -1.0
            target_sign = -base_sign if self.mirrored_input else base_sign
            signed_yaw = target_sign * yaw_ratio
            signed_init = target_sign * (self.initial_yaw if self.initial_yaw is not None else yaw_ratio)
            return signed_yaw >= self.yaw_threshold and (signed_yaw - signed_init) >= self.min_yaw_delta

        if challenge == ChallengeType.MOVE_CLOSER:
            base_h = self.initial_face_h or face_h
            return base_h > 0 and (face_h / base_h) >= 1.20

        return False
