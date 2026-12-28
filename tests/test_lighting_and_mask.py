"""Cảnh báo ánh sáng và mẫu đeo khẩu trang khi đăng ký."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from core.config import config
from core.face_detector import DetectedFace
from core.face_quality import LightingMonitor, lighting_issue
from core.mask_augment import add_synthetic_mask
from core.pipeline import FaceRecognitionPipeline

LANDMARKS = np.array([[270, 200], [370, 200], [320, 250], [285, 300], [355, 300]], dtype=np.float32)


def _frame(level):
    return np.full((480, 640, 3), level, np.uint8)


def _aligned(level):
    return np.full((112, 112, 3), level, np.uint8)


class TestLighting(unittest.TestCase):
    def test_normal_light_is_silent(self):
        for level in (70, 130, 200, 235):
            self.assertEqual(lighting_issue(_frame(120), _aligned(level)), "")

    def test_dark_bright_and_backlit_faces(self):
        self.assertEqual(lighting_issue(_frame(30), _aligned(25)), "dark")
        self.assertEqual(lighting_issue(_frame(200), _aligned(30)), "backlit")
        self.assertEqual(lighting_issue(_frame(120), _aligned(252)), "bright")

    def test_scene_is_used_when_no_face_is_visible(self):
        self.assertEqual(lighting_issue(_frame(10)), "dark")
        self.assertEqual(lighting_issue(_frame(255)), "bright")
        self.assertEqual(lighting_issue(_frame(100)), "")

    def test_invalid_input_never_raises(self):
        self.assertEqual(lighting_issue(None), "")
        self.assertEqual(lighting_issue(_frame(100), MagicMock()), "")

    def test_message_does_not_flicker(self):
        monitor = LightingMonitor(frames=3)
        self.assertEqual([monitor.update(x) for x in ("dark", "", "dark", "dark")], ["", "", "", ""])
        self.assertEqual(monitor.update("dark"), "dark")
        self.assertEqual(monitor.update(""), "dark")
        monitor.update("")
        self.assertEqual(monitor.update(""), "")

    def test_kiosk_shows_and_hides_notice(self):
        from PySide6.QtWidgets import QApplication

        from ui.kiosk.lighting_notice import LightingNotice
        from ui.kiosk.presentation import format_lighting

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)
        notice = LightingNotice()
        for issue in ("dark", "bright", "backlit"):
            notice.show_message(format_lighting(issue))
            self.assertFalse(notice.isHidden())
            self.assertTrue(notice.text())
        notice.show_message(format_lighting(""))
        self.assertTrue(notice.isHidden())

    def test_only_one_lighting_message_at_a_time(self):
        from dataclasses import replace

        from PySide6.QtWidgets import QApplication

        from application.controllers.kiosk_controller import KioskController
        from application.workers.kiosk_models import CameraState, KioskLightingStatus
        from ui.kiosk.kiosk_window import KioskWindow

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)
        window = KioskWindow(KioskController(resources=MagicMock(is_initialized=True)), auto_start_on_show=False)
        self.addCleanup(window.shutdown)
        low = replace(
            window.controller.get_ui_state(),
            camera_state=CameraState.RUNNING,
            lighting_status=KioskLightingStatus.LOW_LIGHT,
        )
        window._apply_ui_state(low)
        self.assertTrue(window.lighting_label.isHidden())
        self.assertFalse(window.lighting_badge.isHidden())
        window._apply_ui_state(replace(low, lighting="backlit"))
        self.assertFalse(window.lighting_label.isHidden())
        self.assertTrue(window.lighting_badge.isHidden())

    def test_worker_passes_lighting_to_the_screen(self):
        from application.services.models import ServiceResult
        from application.workers.recognition_worker import RecognitionWorker
        from core.pipeline import FrameResult

        worker = RecognitionWorker(MagicMock())
        res = ServiceResult.success(FrameResult(results=[], frame_time_ms=1.0, face_count=0, lighting="dark"))
        packets = [worker.evaluate_service_result(res, 640, 480, float(i), i) for i in range(1, 4)]
        self.assertEqual([p.lighting for p in packets], ["", "", "dark"])


class TestMaskSamples(unittest.TestCase):
    def _pipeline(self):
        p = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)
        p._initialized = True
        p.detector, p.recognizer, p.store = MagicMock(), MagicMock(), MagicMock()
        p.store.employee_exists.return_value = False
        p.store.add_multiple_embeddings.side_effect = lambda **kw: [str(i) for i in range(len(kw["embeddings"]))]
        vec = np.zeros(512, np.float32)
        vec[0] = 1.0
        p.recognizer.extract_embedding.side_effect = lambda img, face: SimpleNamespace(embedding=vec, aligned_face=None)
        return p

    def _register(self, landmarks, n=4):
        p = self._pipeline()
        p.detector.detect.return_value = [DetectedFace(np.array([230, 130, 410, 360]), landmarks, 0.9)]
        ok, msg = p.register_employee("EMP1", "A", [_frame(120) for _ in range(n)])
        self.assertTrue(ok, msg)
        return p.store.add_multiple_embeddings.call_args.kwargs["embeddings"]

    def test_mask_covers_mouth_but_not_eyes_and_keeps_original(self):
        image = _frame(120)
        out = add_synthetic_mask(image, LANDMARKS)
        self.assertTrue((image == 120).all())
        self.assertFalse((out[300, 320] == 120).all())
        self.assertTrue((out[200, 270] == 120).all() and (out[200, 370] == 120).all())

    def test_bad_landmarks_are_ignored(self):
        self.assertIsNone(add_synthetic_mask(_frame(120), np.zeros((5, 2))))

    def test_two_mask_samples_are_added(self):
        self.assertEqual(len(self._register(LANDMARKS)), 6)

    def test_turned_faces_get_no_mask_sample(self):
        turned = LANDMARKS.copy()
        turned[2, 0] += 30
        self.assertEqual(len(self._register(turned)), 4)

    def test_can_be_switched_off(self):
        with patch.object(config, "ENROLL_MASK_SAMPLES", False):
            self.assertEqual(len(self._register(LANDMARKS)), 4)


if __name__ == "__main__":
    unittest.main()
