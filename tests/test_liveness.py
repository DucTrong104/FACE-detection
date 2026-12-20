"""
Unit tests cho OLPAI v1.2.0 — Basic Anti-Spoofing (Challenge-Response Liveness).

Chạy từ thư mục face_recognition_pipeline:
    python -m unittest core/test_liveness.py -v
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.liveness import ChallengeType, LivenessChallenge


def _make_landmarks(left_eye_x: float, right_eye_x: float, nose_x: float) -> np.ndarray:
    return np.array(
        [
            [left_eye_x, 100.0],
            [right_eye_x, 100.0],
            [nose_x, 120.0],
            [left_eye_x + 5.0, 140.0],
            [right_eye_x - 5.0, 140.0],
        ],
        dtype=np.float32,
    )


class TestLivenessChallenge(unittest.TestCase):
    def test_turn_left_completion(self):
        lc = LivenessChallenge(timeout_sec=8.0)
        bbox = np.array([100.0, 100.0, 300.0, 300.0])
        with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_LEFT):
            # Khởi tạo với mặt nhìn thẳng (nose ở giữa 150)
            st1 = lc.update("EMP1", _make_landmarks(100.0, 200.0, 150.0), bbox, 720, now=10.0)
            self.assertIsNotNone(st1)
            self.assertFalse(st1.passed)
            self.assertEqual(st1.challenge, ChallengeType.TURN_LEFT)

            # Quay trái: mũi lệch sang trái (nose_x=120 -> yaw_ratio = -0.30 < -0.18)
            st2 = lc.update("EMP1", _make_landmarks(100.0, 200.0, 120.0), bbox, 720, now=11.0)
            self.assertTrue(st2.passed)

    def test_turn_right_completion(self):
        lc = LivenessChallenge(timeout_sec=8.0)
        bbox = np.array([100.0, 100.0, 300.0, 300.0])
        with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_RIGHT):
            lc.update("EMP1", _make_landmarks(100.0, 200.0, 150.0), bbox, 720, now=10.0)
            st2 = lc.update("EMP1", _make_landmarks(100.0, 200.0, 180.0), bbox, 720, now=11.0)
            self.assertTrue(st2.passed)

    def test_move_closer_completion(self):
        lc = LivenessChallenge(timeout_sec=8.0)
        lm = _make_landmarks(100.0, 200.0, 150.0)
        with patch("core.liveness.random.choice", return_value=ChallengeType.MOVE_CLOSER):
            # Ban đầu face_h = 150 (< 0.35 * 720 = 252)
            st1 = lc.update("EMP1", lm, np.array([100.0, 100.0, 250.0, 250.0]), 720, now=10.0)
            self.assertFalse(st1.passed)

            # Tiến sát: face_h = 200 (>= 1.20 * 150 = 180)
            st2 = lc.update("EMP1", lm, np.array([100.0, 100.0, 300.0, 300.0]), 720, now=11.5)
            self.assertTrue(st2.passed)

    def test_move_closer_does_not_instant_pass_when_face_is_already_large(self):
        lc = LivenessChallenge(timeout_sec=8.0)
        lm = _make_landmarks(100.0, 200.0, 150.0)
        # Khuôn mặt đã chiếm 50% chiều cao khung hình (360 / 720 = 0.50 >= 0.35)
        large_bbox = np.array([100.0, 100.0, 460.0, 460.0])
        with patch("core.liveness.random.choice", return_value=ChallengeType.MOVE_CLOSER):
            st1 = lc.update("EMP1", lm, large_bbox, 720, now=10.0)
            self.assertIsNotNone(st1)
            self.assertFalse(st1.passed)

            # Giữ nguyên kích thước vẫn chưa pass
            st2 = lc.update("EMP1", lm, large_bbox, 720, now=11.0)
            self.assertFalse(st2.passed)

            # Chỉ pass khi thực sự tiến gần hơn (>= 1.20 * 360 = 432)
            closer_bbox = np.array([80.0, 60.0, 520.0, 500.0])  # height = 440
            st3 = lc.update("EMP1", lm, closer_bbox, 720, now=12.0)
            self.assertTrue(st3.passed)

    def test_timeout_and_missing_face(self):
        lc = LivenessChallenge(timeout_sec=5.0)
        bbox = np.array([100.0, 100.0, 300.0, 300.0])
        lm = _make_landmarks(100.0, 200.0, 150.0)
        with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_LEFT):
            lc.update("EMP1", lm, bbox, 720, now=0.0)
            # Quá thời gian 5s
            st_timeout = lc.update("EMP1", lm, bbox, 720, now=6.0)
            self.assertFalse(st_timeout.passed)
            self.assertTrue(st_timeout.timed_out)

            # Mất khuôn mặt -> trả về None và reset
            self.assertIsNone(lc.update(None, None, None, 720, now=7.0))


if __name__ == "__main__":
    unittest.main()
