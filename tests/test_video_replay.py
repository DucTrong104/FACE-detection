"""Giơ điện thoại hoặc phát video quay đầu trước camera không được chấm công."""

import random
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from application.services.models import ServiceResult
from application.workers.kiosk_models import LivenessPhase
from application.workers.recognition_worker import RecognitionWorker
from core.face_detector import DetectedFace
from core.liveness import ChallengeType, LivenessChallenge
from core.pipeline import FrameResult, RecognitionResult, RecognitionStatus

BOX = (540, 250, 740, 490)
FPS = 20


def make(**kw):
    return LivenessChallenge(timeout_sec=12, required_steps=2, quick_score=0.8, guard=True, **kw)


def marks(yaw):
    return np.array([[600, 340], [680, 340], [640 + 80 * yaw, 390], [610, 440], [670, 440]], np.float32)


def feed(lc, now, yaw=0.0, score=0.99, box=BOX):
    return lc.update("E1", marks(yaw), np.array(box, float), 720, now=now, real_score=score)


def hold(lc, start, seconds, **kw):
    for i in range(int(seconds * FPS)):
        state = feed(lc, start + i / FPS, **kw)
    return state


def test_real_person_passes_with_one_turn_in_two_seconds():
    lc = make()
    with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_LEFT):
        assert not hold(lc, 0.0, 1.5).passed
        assert feed(lc, 1.6, yaw=0.3).passed


def rocking_video_passes(score_of, seed):
    random.seed(seed)
    lc = make()
    phase = random.random() * 3
    return any(
        feed(lc, i / FPS, yaw=0.3 * np.sin(2 * np.pi * (i / FPS + phase) / 3), score=score_of()).passed
        for i in range(60 * FPS)
    )


def test_looping_head_turn_video_never_passes_even_with_perfect_score():
    assert not any(rocking_video_passes(lambda: 0.99, s) for s in range(40))


def test_looping_video_with_jumping_score_never_passes():
    assert not any(rocking_video_passes(lambda: 0.95 if random.random() < 0.3 else 0.02, s) for s in range(40))


def test_low_score_gets_no_turn_instruction_and_is_blocked():
    lc = make()
    state = hold(lc, 0.0, 1.2, score=0.01)
    assert state.spoof_suspected
    # Điểm bỗng nhảy cao cũng không gỡ được chặn ngay
    assert feed(lc, 5.0, score=0.99).spoof_suspected
    assert not hold(lc, 12.0, 0.3).spoof_suspected


def test_a_few_good_frames_do_not_outweigh_the_attempt():
    lc = make()
    states = [feed(lc, i / FPS, score=0.99 if i % 2 else 0.01) for i in range(8 * FPS)]
    assert not any(s.passed for s in states)
    assert lc.waiting_for_center or states[-1].spoof_suspected


def test_turn_that_starts_before_the_instruction_fails():
    lc = make()
    with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_LEFT):
        t = 0.0
        while lc.waiting_for_center or not lc.in_progress:
            feed(lc, t)
            t += 0.05
        assert feed(lc, t, yaw=0.3).timed_out


def test_scores_of_another_face_do_not_count():
    """Đo điểm bằng mặt thật rồi đưa điện thoại vào chỗ khác: phải bắt đầu lại."""
    lc = make()
    hold(lc, 0.0, 1.5)
    feed(lc, 1.55, box=(100, 100, 300, 340))
    assert lc.waiting_for_center


def test_face_too_close_hides_the_phone_edges():
    lc = make()
    state = hold(lc, 0.0, 2.0, box=(400, 100, 880, 600))
    assert state.too_close and not state.passed


def result(box, score):
    return RecognitionResult(
        status=RecognitionStatus.RECOGNIZED,
        detected_face=DetectedFace(bbox=np.array(box), landmarks=marks(0.0), score=0.9,
                                   face_image=np.zeros((4, 4, 3), np.uint8)),
        embedding=None,
        match=SimpleNamespace(employee_id="E1", full_name="An", similarity=0.9, payload={}),
        processing_time_ms=1.0,
        real_score=score,
    )


@pytest.mark.parametrize("scores", [(0.99, 0.99), (0.01, 0.99)])
def test_same_person_twice_in_the_picture_is_a_spoof(scores):
    worker = RecognitionWorker(MagicMock(), liveness=make())
    faces = [result(BOX, scores[0]), result((900, 300, 1060, 500), scores[1])]
    res = ServiceResult.success(FrameResult(results=faces, frame_time_ms=1.0, face_count=2))
    assert worker.evaluate_service_result(res, 1280, 720, 1.0, 1).liveness.phase == LivenessPhase.SPOOF_SUSPECTED
