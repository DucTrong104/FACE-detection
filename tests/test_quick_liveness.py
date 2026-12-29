"""Quay đầu một lần khi điểm người thật cao, đủ số lần khi nghi ngờ."""

from unittest.mock import patch

import numpy as np
import pytest

from core.liveness import ChallengeType, LivenessChallenge

BOX = np.array([100.0, 100.0, 300.0, 300.0])
LEFT, RIGHT = 0.2, -0.2


@pytest.fixture(autouse=True)
def always_left():
    with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_LEFT):
        yield


def make(**kw):
    return LivenessChallenge(timeout_sec=12, required_steps=2, quick_score=0.8, **kw)


def feed(lc, yaw, now, score=0.95, light="normal"):
    marks = np.array([[100, 100], [200, 100], [150 + yaw * 100, 120], [105, 140], [195, 140]], dtype=np.float32)
    return lc.update("NV1", marks, BOX, 720, now=now, real_score=score, lighting_condition=light)


def look_then_turn(lc, start=0.0, yaw=LEFT, **kw):
    for i in range(5):
        feed(lc, 0.0, start + i * 0.03, **kw)
    return feed(lc, yaw, start + 1.0, **kw)


def test_clear_real_face_needs_one_turn():
    assert look_then_turn(make()).passed


def test_high_score_alone_never_passes():
    lc = make()
    assert not any(feed(lc, 0.0, i * 0.03, score=1.0).passed for i in range(300))


@pytest.mark.parametrize("kw", [{"score": 0.6}, {"score": None}, {"light": "low_light"}])
def test_doubtful_face_needs_both_turns(kw):
    lc = make()
    first = look_then_turn(lc, **kw)
    assert not first.passed
    assert first.total_steps == 2
    feed(lc, 0.0, 1.3, **kw)
    feed(lc, 0.0, 1.4, **kw)
    feed(lc, LEFT, 2.0, **kw)
    assert feed(lc, LEFT, 2.1, **kw).passed


def test_low_score_is_still_rejected():
    lc = make()
    look_then_turn(lc, score=0.2)
    feed(lc, 0.0, 1.3, score=0.2)
    assert feed(lc, LEFT, 2.0, score=0.2).spoof_suspected


def test_abandoned_attempt_requires_both_turns():
    """Giơ ảnh lên, thấy hướng không hợp rồi cất đi thử lại thì không còn được đi đường nhanh."""
    lc = make()
    feed(lc, 0.0, 0.0)
    lc.update(None, None, None, 720, now=0.5)
    assert not look_then_turn(lc, start=1.0).passed
    lc.reset()
    assert look_then_turn(lc, start=60.0).passed


def test_wrong_turn_requires_both_turns():
    lc = make()
    look_then_turn(lc, yaw=RIGHT)
    assert feed(lc, RIGHT, 1.5).wrong_turn
    assert not look_then_turn(lc, start=3.0).passed


def test_quick_mode_is_off_by_default():
    assert not look_then_turn(LivenessChallenge(timeout_sec=12, required_steps=2)).passed
