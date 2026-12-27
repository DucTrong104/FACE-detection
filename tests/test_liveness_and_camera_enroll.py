"""Hồi quy cho lỗi 'quay trái/phải luôn báo sai' và cho đăng ký trực tiếp bằng camera."""

import os
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from application.services.models import ServiceResult
from application.workers.enrollment_worker import EnrollmentGuide, EnrollmentWorker, EnrollPose
from application.workers.kiosk_models import LivenessPhase
from application.workers.recognition_worker import RecognitionWorker
from core.camera_settings import load_camera_mirrored, save_camera_mirrored
from core.face_detector import DetectedFace
from core.liveness import ChallengeType, LivenessChallenge
from core.pipeline import FrameResult, RecognitionResult, RecognitionStatus

BBOX = np.array([540, 250, 740, 490])
CHOICE = "core.liveness.random.choice"


def _landmarks(yaw):
    return np.array([[600, 340], [680, 340], [640 + 80 * yaw, 390], [610, 440], [670, 440]], np.float32)


def _face(yaw=0.0, bbox=BBOX, score=0.9):
    return DetectedFace(bbox=np.array(bbox), landmarks=_landmarks(yaw), score=score,
                        face_image=np.zeros((4, 4, 3), np.uint8))


def _match(emp):
    return SimpleNamespace(employee_id=emp, full_name=emp, similarity=0.9)


def _result(yaw, emp="E1", bbox=BBOX, real=0.95):
    ok = emp is not None
    return RecognitionResult(
        status=RecognitionStatus.RECOGNIZED if ok else RecognitionStatus.UNKNOWN,
        detected_face=_face(yaw, bbox), embedding=None, match=_match(emp) if ok else None,
        processing_time_ms=1.0, real_score=real if ok else None,
    )


class TestTurnCountedFairly(unittest.TestCase):
    def _feed(self, lc, yaws, dt=0.35, start=0.0):
        states = [lc.update("E1", _landmarks(y), BBOX, 720, now=start + i * dt) for i, y in enumerate(yaws)]
        return states

    def test_challenge_waits_until_user_looks_straight(self):
        lc = LivenessChallenge(required_steps=1)
        with patch(CHOICE, return_value=ChallengeType.TURN_LEFT):
            states = self._feed(lc, [-0.35, -0.30, -0.25, 0.0, 0.25])
        self.assertFalse(any(s.timed_out or s.locked for s in states))
        self.assertTrue(states[-1].passed)

    def test_single_noisy_frame_is_not_a_wrong_turn(self):
        lc = LivenessChallenge(required_steps=1)
        with patch(CHOICE, return_value=ChallengeType.TURN_LEFT):
            states = self._feed(lc, [0.0] * 5 + [-0.30, 0.0, 0.25])
        self.assertFalse(any(s.timed_out for s in states))
        self.assertTrue(states[-1].passed)

    def test_holding_the_wrong_direction_still_fails(self):
        lc = LivenessChallenge(required_steps=1)
        with patch(CHOICE, return_value=ChallengeType.TURN_LEFT):
            states = self._feed(lc, [0.0] * 5 + [-0.30] * 3)
        self.assertTrue(states[-1].wrong_turn)

    def test_camera_placed_off_axis_does_not_block_user(self):
        lc = LivenessChallenge(required_steps=1)
        with patch(CHOICE, return_value=ChallengeType.TURN_RIGHT):
            states = self._feed(lc, [0.15] * 8 + [-0.02])
        self.assertTrue(states[-1].passed)

    def test_slow_cpu_user_with_reaction_delay_passes(self):
        """2.8 FPS, phản xạ 0.8 giây, nhiễu landmark: người làm đúng phải đạt gần như luôn luôn."""
        rng = random.Random(3)
        passed = locked = 0
        for _ in range(200):
            lc = LivenessChallenge(timeout_sec=12, required_steps=2)
            yaw, target, seen, seen_at = 0.0, 0.0, None, 0.0
            for i in range(120):
                now = i * 0.36
                st = lc.update("E1", _landmarks(yaw + rng.gauss(0, 0.02)), BBOX, 720, now=now, real_score=0.9)
                locked += st.locked
                if st.passed:
                    passed += 1
                    break
                cue = "center" if lc.waiting_for_center or st.timed_out else lc.challenge
                if cue != seen:
                    seen, seen_at = cue, now
                if now - seen_at >= 0.8:
                    target = {"center": 0.0, ChallengeType.TURN_LEFT: 0.32, ChallengeType.TURN_RIGHT: -0.32}[seen]
                yaw += max(-0.2, min(0.2, target - yaw))
        self.assertGreaterEqual(passed, 198)
        self.assertEqual(locked, 0)


    def test_fast_head_shaking_video_is_mostly_rejected(self):
        for fps in (3, 10):
            rng, passed = random.Random(1), 0
            for _ in range(400):
                lc = LivenessChallenge(timeout_sec=12, required_steps=2)
                phase = rng.random() * 2
                for i in range(12 * fps):
                    yaw = 0.3 * np.sin(np.pi * (i / fps + phase))
                    st = lc.update("E1", _landmarks(yaw), BBOX, 720, now=i / fps)
                    if st.passed or st.timed_out:
                        passed += st.passed
                        break
            self.assertLess(passed / 400, 0.45)


class TestIdentityLostWhileTurning(unittest.TestCase):
    """Khi quay đầu, ArcFace có thể không nhận ra: phiên xác thực phải được giữ."""

    def setUp(self):
        self.lc = LivenessChallenge(timeout_sec=12, required_steps=1)
        self.worker = RecognitionWorker(MagicMock(), liveness=self.lc)
        self.seq = 0

    def _step(self, *results, dt=0.35):
        self.seq += 1
        res = ServiceResult.success(FrameResult(results=list(results), frame_time_ms=1.0, face_count=len(results)))
        return self.worker.evaluate_service_result(res, 1280, 720, self.seq * dt, self.seq).liveness

    def test_turn_with_unknown_identity_completes_after_looking_back(self):
        with patch(CHOICE, return_value=ChallengeType.TURN_LEFT):
            for _ in range(3):
                self._step(_result(0.0))
            for _ in range(5):  # nhiều hơn grace_frames
                snap = self._step(_result(0.35, emp=None))
                self.assertFalse(snap.passed)
                self.assertEqual(snap.phase, LivenessPhase.RETURN_CENTER)
            # Nhìn thẳng nhưng vẫn chưa nhận ra ai: không được đạt
            self.assertFalse(self._step(_result(0.0, emp=None)).passed)
            self.assertTrue(self._step(_result(0.0)).passed)

    def test_face_somewhere_else_or_another_employee_is_not_tracked(self):
        with patch(CHOICE, return_value=ChallengeType.TURN_LEFT):
            for _ in range(3):
                self._step(_result(0.0))
            for _ in range(5):
                snap = self._step(_result(0.35, emp=None, bbox=[60, 60, 200, 220]))
            self.assertEqual(snap.phase, LivenessPhase.INACTIVE)
            for _ in range(3):
                self._step(_result(0.0))
            snap = self._step(_result(0.35, emp="E2"))
        self.assertFalse(snap.passed)
        self.assertEqual(self.lc.employee_id, "E2")

    def test_tracking_expires(self):
        with patch(CHOICE, return_value=ChallengeType.TURN_LEFT):
            for _ in range(3):
                self._step(_result(0.0))
            for _ in range(20):
                snap = self._step(_result(0.05, emp=None))
        self.assertEqual(snap.phase, LivenessPhase.INACTIVE)


class TestEnrollmentGuide(unittest.TestCase):
    def _run(self, guide, yaws, sharp=100.0):
        out = []
        for i, y in enumerate(yaws):
            out.append(guide.feed([_face(y)], lambda _f: sharp, i * 0.35))
        return out

    def test_captures_center_left_right(self):
        guide = EnrollmentGuide()
        out = self._run(guide, [0.0] * 6 + [0.3] * 4 + [0.0] + [-0.3] * 4)
        self.assertTrue(guide.done)
        self.assertEqual(sum(take for _, take in out), 4)
        self.assertFalse(guide.mirror_suspected)

    def test_reversed_camera_is_detected(self):
        guide = EnrollmentGuide()
        self._run(guide, [0.0] * 6 + [-0.3] * 4 + [0.0] + [0.3] * 4)
        self.assertTrue(guide.done)
        self.assertTrue(guide.mirror_suspected)

    def test_bad_frames_are_refused(self):
        guide = EnrollmentGuide([EnrollPose.CENTER])
        self._run(guide, [0.0] * 5, sharp=1.0)
        for faces in ([], [_face(), _face()], [_face(bbox=[600, 300, 660, 380])], [_face(score=0.2)], [_face(0.3)]):
            for i in range(4):
                self.assertFalse(guide.feed(faces, lambda _f: 100.0, 10.0 + i)[1])
        self.assertEqual(guide.captured, 0)


class TestEnrollmentWorkerAndMirror(unittest.TestCase):
    def _resources(self, mirrored):
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[:, :10] = 255
        cap = MagicMock()
        cap.read.side_effect = lambda: (True, frame.copy())
        res = SimpleNamespace(
            camera_mirrored=mirrored, camera_owner=None,
            pipeline=SimpleNamespace(
                detector=SimpleNamespace(detect=lambda f, raise_on_error=False: [_face()]),
                recognizer=SimpleNamespace(align_face=lambda f, lm: np.random.default_rng(0).integers(
                    0, 255, (112, 112, 3), np.uint8)),
            ),
        )

        def acquire(owner, source=None):
            res.camera_owner = owner
            return cap

        def release(owner=None):
            res.camera_owner = None

        res.acquire_camera, res.release_camera = acquire, release
        return res

    def _capture(self, mirrored):
        res = self._resources(mirrored)
        progress = []
        worker = EnrollmentWorker(res, lambda p: None, progress.append, self.fail,
                                  guide=EnrollmentGuide([EnrollPose.CENTER]))
        worker.start()
        deadline = time.time() + 5
        while not (progress and progress[-1].done) and time.time() < deadline:
            time.sleep(0.02)
        worker.stop()
        self.assertEqual(len(worker.images), 1)
        self.assertIsNone(res.camera_owner)
        return worker.images[0]

    def test_mirrored_camera_is_flipped_back_and_camera_released(self):
        self.assertEqual(self._capture(False)[0, 0, 0], 255)
        flipped = self._capture(True)
        self.assertEqual((flipped[0, 0, 0], flipped[0, -1, 0]), (0, 255))

    def test_setting_round_trip_and_corrupt_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config" / "camera.json"
            self.assertFalse(load_camera_mirrored(path))
            save_camera_mirrored(True, path)
            self.assertTrue(load_camera_mirrored(path))
            path.write_text("[hỏng", encoding="utf-8")
            self.assertFalse(load_camera_mirrored(path))


if __name__ == "__main__":
    unittest.main()
