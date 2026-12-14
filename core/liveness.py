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

    def __init__(self, timeout_sec: float = 8.0):
        self.timeout_sec = timeout_sec
        self.employee_id: Optional[str] = None
        self.challenge: Optional[ChallengeType] = None
        self.start_time: Optional[float] = None
        self.initial_face_h: Optional[float] = None
        self.passed: bool = False

    def reset(self) -> None:
        """Reset toàn bộ trạng thái thử thách."""
        self.employee_id = None
        self.challenge = None
        self.start_time = None
        self.initial_face_h = None
        self.passed = False

    def start(self, employee_id: str, face_h: float, now: Optional[float] = None) -> ChallengeType:
        """Bắt đầu một thử thách ngẫu nhiên mới cho nhân viên."""
        self.employee_id = employee_id
        self.challenge = random.choice(list(ChallengeType))
        self.start_time = now if now is not None else time.time()
        self.initial_face_h = float(face_h)
        self.passed = False
        return self.challenge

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
        # SCRFD 5-point landmarks: [0]=mắt trái, [1]=mắt phải, [2]=mũi
        left_eye_x = float(landmarks[0][0])
        right_eye_x = float(landmarks[1][0])
        nose_x = float(landmarks[2][0])

        eye_dist = abs(right_eye_x - left_eye_x)
        if eye_dist < 1e-3:
            return False

        eye_center_x = (left_eye_x + right_eye_x) / 2.0
        yaw_ratio = (nose_x - eye_center_x) / eye_dist

        if challenge == ChallengeType.TURN_LEFT:
            # Camera đã mirror: quay trái làm mũi lệch về phía trái ảnh (yaw_ratio âm)
            return yaw_ratio < -0.18

        if challenge == ChallengeType.TURN_RIGHT:
            return yaw_ratio > 0.18

        if challenge == ChallengeType.MOVE_CLOSER:
            base_h = self.initial_face_h or face_h
            grew_enough = base_h > 0 and (face_h / base_h) >= 1.20
            close_enough = frame_h > 0 and (face_h / frame_h) >= 0.35
            return grew_enough or close_enough

        return False
