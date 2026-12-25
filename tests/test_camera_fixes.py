"""Unit tests for unflipped camera coordinate mirroring and liveness grace-frame handling."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.attendance_session import IntentAttendanceSession, PriorityZoneSelector, SessionState
from core.face_detector import DetectedFace
from core.liveness import ChallengeType, LivenessChallenge
from core.pipeline import FrameResult, RecognitionResult, RecognitionStatus
from core.vector_store import SearchResult
from scripts.test_camera import mirror_bbox_x, mirror_frame_result, process_recognition_step


def _make_face_result(
    bbox=(400, 300, 560, 500),
    nose_x=480.0,
    left_eye_x=430.0,
    right_eye_x=530.0,
    emp_id="EMP01",
    name="Nguyen Van A",
    recognized=True,
) -> RecognitionResult:
    landmarks = np.array(
        [
            [left_eye_x, 360.0],
            [right_eye_x, 360.0],
            [nose_x, 400.0],
            [left_eye_x + 5.0, 440.0],
            [right_eye_x - 5.0, 440.0],
        ],
        dtype=np.float32,
    )
    df = DetectedFace(
        bbox=np.array(bbox, dtype=np.int32),
        landmarks=landmarks,
        score=0.95,
    )
    match = (
        SearchResult(employee_id=emp_id, full_name=name, similarity=0.80, point_id="1", payload={})
        if recognized
        else None
    )
    status = RecognitionStatus.RECOGNIZED if recognized else RecognitionStatus.UNKNOWN
    return RecognitionResult(
        status=status,
        detected_face=df,
        embedding=None,
        match=match,
        processing_time_ms=10.0,
    )


class TestCameraMirroringAndGraceHold(unittest.TestCase):
    def test_mirror_bbox_and_frame_result_does_not_mutate_original(self):
        orig_res = _make_face_result(bbox=(100, 50, 260, 250), nose_x=180.0)
        fr = FrameResult(results=[orig_res], frame_time_ms=12.0, face_count=1)

        mirrored = mirror_frame_result(fr, frame_w=1280)
        m_bbox = mirrored.results[0].detected_face.bbox.tolist()
        self.assertEqual(m_bbox, [1020, 50, 1180, 250])
        self.assertEqual(orig_res.detected_face.bbox.tolist(), [100, 50, 260, 250])
        self.assertAlmostEqual(float(mirrored.results[0].detected_face.landmarks[2][0]), 1100.0)
        self.assertAlmostEqual(float(orig_res.detected_face.landmarks[2][0]), 180.0)
        self.assertEqual(mirror_bbox_x(np.array([0, 10, 100, 110]), 1280).tolist(), [1180, 10, 1280, 110])

    def test_grace_hold_preserves_liveness_across_transient_drop_and_resets_after_expiry(self):
        selector = PriorityZoneSelector(grace_frames=3)
        session = IntentAttendanceSession(require_liveness=True)
        liveness = LivenessChallenge(timeout_sec=8.0, mirrored_input=False)

        with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_LEFT):
            # Frame 1: nhận diện mặt nhìn thẳng (nose_x=480)
            f1 = _make_face_result(nose_x=480.0)
            sel, passed, prompt, holding = process_recognition_step(
                selector, session, liveness, [f1], 1280, 720, 10.0, False, None, now=10.0
            )
            self.assertIsNotNone(sel)
            self.assertFalse(passed)
            self.assertFalse(holding)
            self.assertEqual(session.state, SessionState.TRACKING)
            self.assertEqual(liveness.challenge, ChallengeType.TURN_LEFT)
            self.assertIsNotNone(prompt)

            # Frame 2 & 3: mất nhận diện thoáng qua 2 frame (< grace_frames=3) -> KHÔNG reset liveness
            for ts in (10.1, 10.2):
                sel, passed, prompt, holding = process_recognition_step(
                    selector, session, liveness, [], 1280, 720, ts, passed, prompt, now=ts
                )
                self.assertIsNone(sel)
                self.assertTrue(holding)
                self.assertEqual(liveness.employee_id, "EMP01")
                self.assertEqual(liveness.challenge, ChallengeType.TURN_LEFT)
                self.assertEqual(session.state, SessionState.TRACKING)

            # Frame 4: nhận diện lại và quay trái (ảnh chưa lật -> nose_x lệch phải = 505, yaw=+0.25) -> PASS
            f_turn = _make_face_result(nose_x=505.0)
            sel, passed, prompt, holding = process_recognition_step(
                selector, session, liveness, [f_turn], 1280, 720, 10.3, passed, prompt, now=10.3
            )
            self.assertIsNotNone(sel)
            self.assertFalse(holding)
            self.assertTrue(passed)
            self.assertEqual(session.liveness_passed_employee_id, "EMP01")

            # Mất mặt vượt quá grace_frames (4 frame trống) -> reset hoàn toàn về IDLE
            for idx in range(4):
                ts = 10.4 + idx * 0.1
                sel, passed, prompt, holding = process_recognition_step(
                    selector, session, liveness, [], 1280, 720, ts, passed, prompt, now=ts
                )
            self.assertFalse(holding)
            self.assertFalse(passed)
            self.assertIsNone(liveness.employee_id)
            self.assertEqual(session.state, SessionState.IDLE)


if __name__ == "__main__":
    unittest.main()
