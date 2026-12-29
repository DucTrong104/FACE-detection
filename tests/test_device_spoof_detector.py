"""Unit tests for lightweight COCO ONNX device spoof detector (YOLOv8n/YOLO11n)."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.device_spoof_detector import (
    DeviceSpoofDetector,
    SpoofDeviceDetection,
    compute_ioa,
    decode_yolo_detections,
    letterbox_rgb,
)
from core.face_detector import DetectedFace
from core.pipeline import FaceRecognitionPipeline, RecognitionResult, RecognitionStatus


class TestDeviceSpoofDetector(unittest.TestCase):
    def test_compute_ioa(self):
        face = (100, 100, 200, 200)  # area = 10,000
        # Phone covers whole face
        self.assertAlmostEqual(compute_ioa(face, (80, 60, 220, 240)), 1.0)
        # Phone covers half the face (x: 150..200)
        self.assertAlmostEqual(compute_ioa(face, (150, 100, 300, 200)), 0.5)
        # Phone beside face (no overlap)
        self.assertAlmostEqual(compute_ioa(face, (250, 100, 350, 250)), 0.0)
        # Degenerate face bbox
        self.assertEqual(compute_ioa((100, 100, 100, 100), (0, 0, 200, 200)), 0.0)

    def test_decode_yolo_detections_and_nms(self):
        # Simulate standard YOLOv8 COCO output shape (1, 84, N)
        # class 67 = cell phone -> row index 4 + 67 = 71
        # class 0  = person     -> row index 4 + 0  = 4 (must be ignored!)
        raw = np.zeros((1, 84, 3), dtype=np.float32)
        # Anchor 0: cell phone at (320, 320, 200, 300) conf=0.82
        raw[0, 0:4, 0] = [320, 320, 200, 300]
        raw[0, 4 + 67, 0] = 0.82
        # Anchor 1: overlapping duplicate cell phone conf=0.65 (suppressed by NMS)
        raw[0, 0:4, 1] = [324, 318, 202, 298]
        raw[0, 4 + 67, 1] = 0.65
        # Anchor 2: person conf=0.99 (ignored because not in TARGET_CLASSES)
        raw[0, 0:4, 2] = [320, 320, 400, 500]
        raw[0, 4 + 0, 2] = 0.99

        dets = decode_yolo_detections(
            raw, frame_w=640, frame_h=640, scale=1.0, pad_x=0.0, pad_y=0.0, conf_threshold=0.30
        )
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].class_id, 67)
        self.assertEqual(dets[0].label, "cell phone")
        self.assertAlmostEqual(dets[0].confidence, 0.82, places=3)
        self.assertEqual(dets[0].bbox, (220.0, 170.0, 420.0, 470.0))

    def test_letterbox_rgb_shape_and_range(self):
        img = np.full((360, 640, 3), 200, dtype=np.uint8)
        blob, scale, pad_x, pad_y = letterbox_rgb(img, input_size=640)
        self.assertEqual(blob.shape, (1, 3, 640, 640))
        self.assertEqual(blob.dtype, np.float32)
        self.assertAlmostEqual(scale, 1.0, places=3)
        self.assertAlmostEqual(pad_x, 0.0, places=3)
        self.assertAlmostEqual(pad_y, 140.0, places=3)
        self.assertGreaterEqual(float(blob.min()), 0.0)
        self.assertLessEqual(float(blob.max()), 1.0)

    def test_check_face_overlap_threshold(self):
        det_on = SpoofDeviceDetection(67, "cell phone", 0.78, (80, 60, 260, 300))
        det_far = SpoofDeviceDetection(62, "tv", 0.85, (400, 100, 600, 300))
        detector = DeviceSpoofDetector(model_path=Path("nonexistent.onnx"), ioa_threshold=0.40)

        hit = detector.check_face_overlap((100, 100, 220, 240), [det_far, det_on])
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0].label, "cell phone")
        self.assertAlmostEqual(hit[1], 1.0)

        miss = detector.check_face_overlap((100, 100, 220, 240), [det_far])
        self.assertIsNone(miss)

    def test_missing_model_is_unavailable_not_crash(self):
        detector = DeviceSpoofDetector(model_path=Path("does_not_exist_yolo.onnx"))
        self.assertFalse(detector.initialize())
        self.assertFalse(detector.available)
        self.assertEqual(detector.detect_devices(np.zeros((100, 100, 3), dtype=np.uint8)), [])

    def test_pipeline_blocks_recognized_face_when_phone_overlaps(self):
        p = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)
        p._initialized = True
        fake_face = DetectedFace(
            bbox=np.array([100, 100, 220, 240], dtype=np.float32),
            landmarks=np.zeros((5, 2), dtype=np.float32),
            score=0.98,
        )
        p.detector = MagicMock()
        p.detector.detect.return_value = [fake_face]

        fake_result = RecognitionResult(
            status=RecognitionStatus.RECOGNIZED,
            detected_face=fake_face,
            embedding=None,
            match=MagicMock(employee_id="EMP01", full_name="Test", similarity=0.85),
            processing_time_ms=10.0,
            real_score=0.95,
        )
        p._process_single_face = MagicMock(return_value=fake_result)

        fake_dev = MagicMock()
        fake_dev.available = True
        phone = SpoofDeviceDetection(67, "cell phone", 0.80, (70, 50, 250, 290))
        fake_dev.detect_devices.return_value = [phone]
        fake_dev.check_face_overlap.return_value = (phone, 1.0)
        p.device_spoof = fake_dev

        frame_res = p.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(frame_res.results[0].real_score, 0.0)
        self.assertEqual(frame_res.results[0].spoof_device_label, "cell phone")
        fake_dev.detect_devices.assert_called_once()

    def test_liveness_triggers_spoof_suspected_immediately_on_device(self):
        from core.liveness import LivenessChallenge

        liv = LivenessChallenge(timeout_sec=10.0, required_steps=2)
        lms = np.array([[40, 40], [80, 40], [60, 60], [45, 80], [75, 80]], dtype=np.float32)
        bbox = np.array([20, 20, 100, 100], dtype=np.float32)
        state = liv.update("EMP01", lms, bbox, frame_h=480, now=1.0, real_score=0.0, spoof_reason="cell phone")
        self.assertIsNotNone(state)
        self.assertTrue(state.spoof_suspected)
        self.assertFalse(state.passed)
        self.assertIn("cell phone", state.prompt)


if __name__ == "__main__":
    unittest.main()
