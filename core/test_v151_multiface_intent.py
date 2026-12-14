"""
Unit tests cho OLPAI v1.5.1 — Multi-Face Recognition, Priority Zone & Intent-Based Attendance.

Chạy từ thư mục face_recognition_pipeline:
    python -m unittest core/test_v151_multiface_intent.py -v
"""

import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.attendance_db import TZ_VN, AttendanceDB
from core.attendance_session import (
    AttendanceNotification,
    IntentAttendanceSession,
    PriorityZoneSelector,
    SessionState,
    get_priority_zone_rect,
)
from core.face_detector import DetectedFace
from core.pipeline import (
    FaceRecognitionPipeline,
    RecognitionResult,
    RecognitionStatus,
)
from core.vector_store import SearchResult


def _make_face(x1: int, y1: int, x2: int, y2: int, emp_id: str, name: str, recognized: bool = True) -> RecognitionResult:
    df = DetectedFace(
        bbox=np.array([x1, y1, x2, y2], dtype=np.float32),
        landmarks=np.zeros((5, 2), dtype=np.float32),
        score=0.95,
    )
    match = SearchResult(employee_id=emp_id, full_name=name, similarity=0.85, point_id="1", payload={}) if recognized else None
    status = RecognitionStatus.RECOGNIZED if recognized else RecognitionStatus.UNKNOWN
    return RecognitionResult(
        status=status,
        detected_face=df,
        embedding=None,
        match=match,
        processing_time_ms=5.0,
    )


class TestMultiFaceIsolation(unittest.TestCase):
    def test_one_face_exception_does_not_block_other(self):
        pipeline = FaceRecognitionPipeline.__new__(FaceRecognitionPipeline)
        pipeline._initialized = True
        pipeline.MIN_FACE_SIZE = 30
        pipeline.MIN_FACE_SCORE = 0.5

        f1 = DetectedFace(bbox=np.array([10, 10, 100, 100]), landmarks=np.zeros((5, 2)), score=0.9)
        f2 = DetectedFace(bbox=np.array([200, 10, 300, 100]), landmarks=np.zeros((5, 2)), score=0.9)
        pipeline.detector = MagicMock()
        pipeline.detector.detect.return_value = [f1, f2]

        ok_res = _make_face(200, 10, 300, 100, "EMP02", "User B")
        pipeline._process_single_face = MagicMock(side_effect=[RuntimeError("align failed"), ok_res])

        frame_res = pipeline.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(frame_res.face_count, 2)
        self.assertEqual(frame_res.results[0].status, RecognitionStatus.ERROR)
        self.assertEqual(frame_res.results[1].status, RecognitionStatus.RECOGNIZED)
        self.assertEqual(frame_res.results[1].employee_id, "EMP02")


class TestPriorityZone(unittest.TestCase):
    def test_zone_geometry_and_empty_zone(self):
        x1, y1, x2, y2 = get_priority_zone_rect(1000, 1000)
        self.assertEqual((x1, y1, x2, y2), (375, 325, 625, 675))

        sel = PriorityZoneSelector()
        # Không có khuôn mặt nào -> None
        self.assertIsNone(sel.select([], 1000, 1000))

        # 1 khuôn mặt ngoài vùng vẫn được chọn
        outside_small = _make_face(10, 10, 100, 100, "EMP01", "OutsideSmall")
        self.assertEqual(sel.select([outside_small], 1000, 1000).employee_id, "EMP01")

        # Nhiều khuôn mặt đều ngoài vùng -> chọn mặt lớn nhất
        sel.reset()
        outside_large = _make_face(10, 10, 250, 250, "EMP02", "OutsideLarge")
        self.assertEqual(sel.select([outside_small, outside_large], 1000, 1000).employee_id, "EMP02")

        # Có 1 mặt trong vùng (dù nhỏ hơn mặt ngoài vùng) -> ưu tiên mặt trong vùng
        sel.reset()
        inside = _make_face(450, 450, 520, 520, "EMP03", "Inside")
        self.assertEqual(sel.select([outside_large, inside], 1000, 1000).employee_id, "EMP03")

    def test_largest_face_priority_and_hysteresis(self):
        sel = PriorityZoneSelector(grace_frames=2, switch_frames=3, area_ratio=1.25)
        small = _make_face(400, 400, 500, 500, "EMP01", "Small")       # area 10,000
        large = _make_face(400, 400, 550, 550, "EMP02", "Large")       # area 22,500

        # Cả 2 vào cùng lúc -> chọn mặt lớn hơn (EMP02)
        chosen = sel.select([small, large], 1000, 1000)
        self.assertEqual(chosen.employee_id, "EMP02")

        # EMP01 lớn hơn một chút nhưng chưa đủ switch_frames -> vẫn giữ EMP02
        slightly_larger = _make_face(400, 400, 600, 600, "EMP01", "Big1")  # area 40,000
        self.assertEqual(sel.select([slightly_larger, large], 1000, 1000).employee_id, "EMP02")
        self.assertEqual(sel.select([slightly_larger, large], 1000, 1000).employee_id, "EMP02")
        # Frame thứ 3 liên tiếp mới chuyển sang EMP01
        self.assertEqual(sel.select([slightly_larger, large], 1000, 1000).employee_id, "EMP01")

    def test_temporary_disappearance_with_other_face_present(self):
        sel = PriorityZoneSelector(grace_frames=2, switch_frames=3)
        f_a = _make_face(400, 400, 550, 550, "EMP01", "User A")
        f_b = _make_face(400, 400, 500, 500, "EMP02", "User B")

        self.assertEqual(sel.select([f_a, f_b], 1000, 1000).employee_id, "EMP01")
        # EMP01 không còn trong danh sách nhưng EMP02 đang ở trong vùng -> chuyển ngay sang EMP02 không bị trễ
        self.assertEqual(sel.select([f_b], 1000, 1000).employee_id, "EMP02")
        # Khi không có mặt nào trong khung hình -> giữ grace_frames rồi mới reset
        self.assertIsNone(sel.select([], 1000, 1000))
        self.assertEqual(sel.selected_id, "EMP02")
        self.assertIsNone(sel.select([], 1000, 1000))
        self.assertIsNone(sel.select([], 1000, 1000))
        self.assertIsNone(sel.selected_id)

    def test_immediate_selection_outside_zone_and_zone_entry_priority(self):
        sel = PriorityZoneSelector()
        outside = _make_face(10, 10, 150, 150, "EMP01", "Outside")
        inside = _make_face(450, 450, 530, 530, "EMP02", "Inside")

        # 1 mặt ngoài vùng -> chọn ngay lập tức ở frame đầu tiên
        self.assertEqual(sel.select([outside], 1000, 1000).employee_id, "EMP01")
        # Có mặt vào trong vùng -> ưu tiên chuyển ngay sang mặt trong vùng
        self.assertEqual(sel.select([outside, inside], 1000, 1000).employee_id, "EMP02")

    def test_scenario_a_outside_vs_scenario_b_inside_latency_equivalence(self):
        # So sánh độ trễ chọn mặt & cập nhật session giữa Scenario A (ngoài vùng) và Scenario B (trong vùng)
        face_out = _make_face(20, 20, 170, 170, "EMP01", "Outside")
        face_in = _make_face(425, 425, 575, 575, "EMP01", "Inside")
        now_ts = time.time()

        t_a0 = time.perf_counter()
        sel_a = PriorityZoneSelector()
        sess_a = IntentAttendanceSession(require_liveness=True)
        chosen_a = sel_a.select([face_out], 1000, 1000)
        sess_a.update_tracking(chosen_a, result_timestamp=now_ts)
        dt_a_ms = (time.perf_counter() - t_a0) * 1000

        t_b0 = time.perf_counter()
        sel_b = PriorityZoneSelector()
        sess_b = IntentAttendanceSession(require_liveness=True)
        chosen_b = sel_b.select([face_in], 1000, 1000)
        sess_b.update_tracking(chosen_b, result_timestamp=now_ts)
        dt_b_ms = (time.perf_counter() - t_b0) * 1000

        self.assertEqual(chosen_a.employee_id, "EMP01")
        self.assertEqual(chosen_b.employee_id, "EMP01")
        self.assertEqual(sess_a.state, SessionState.TRACKING)
        self.assertEqual(sess_b.state, SessionState.TRACKING)
        # Cả hai đều chọn ngay ở frame đầu tiên (< 5ms)
        self.assertLess(dt_a_ms, 5.0)
        self.assertLess(dt_b_ms, 5.0)


class TestIntentAttendanceSession(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db = AttendanceDB(str(Path(self.tmp_dir.name) / "intent.db"))

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_recognition_alone_never_writes_attendance(self):
        session = IntentAttendanceSession()
        face = _make_face(400, 400, 550, 550, "EMP01", "Nguyen Van A")
        session.update_tracking(face)
        self.assertEqual(session.state, SessionState.TRACKING)
        self.assertEqual(self.db.get_today(), [])

    def test_explicit_check_in_and_check_out_and_duplicate_prevention(self):
        session = IntentAttendanceSession()
        face = _make_face(400, 400, 550, 550, "EMP01", "Nguyen Van A")
        session.update_tracking(face)

        self.assertTrue(session.request_intent("check_in"))
        self.assertEqual(session.state, SessionState.PENDING_CONFIRM)

        res1 = session.confirm(self.db)
        self.assertEqual(res1["action"], "check_in")
        self.assertEqual(session.state, SessionState.TRACKING)

        # Gửi confirm lần 2 khi chưa request_intent -> None
        self.assertIsNone(session.confirm(self.db))

        # Request check_in trùng -> bị từ chối bởi AttendanceDB
        self.assertTrue(session.request_intent("check_in"))
        res_dup = session.confirm(self.db)
        self.assertEqual(res_dup["action"], "rejected")

    def test_face_disappearance_or_identity_change_cancels_confirmation(self):
        session = IntentAttendanceSession()
        face_a = _make_face(400, 400, 550, 550, "EMP01", "User A")
        face_b = _make_face(400, 400, 550, 550, "EMP02", "User B")

        session.update_tracking(face_a)
        session.request_intent("check_in")
        self.assertEqual(session.state, SessionState.PENDING_CONFIRM)

        # Đổi sang người B -> tự động hủy
        session.update_tracking(face_b)
        self.assertEqual(session.state, SessionState.TRACKING)
        self.assertIsNone(session.pending_action)

        # Mất mặt khi đang PENDING_CONFIRM -> tự động hủy về IDLE
        session.request_intent("check_in")
        session.update_tracking(None)
        self.assertEqual(session.state, SessionState.IDLE)
        self.assertEqual(self.db.get_today(), [])

    def test_bbox_discontinuity_same_id_cancels_confirmation(self):
        session = IntentAttendanceSession(min_iou=0.25)
        face_pos1 = _make_face(350, 350, 450, 450, "EMP01", "User A")
        face_pos2 = _make_face(550, 550, 650, 650, "EMP01", "User A")  # IoU = 0

        session.update_tracking(face_pos1, result_timestamp=100.0)
        self.assertTrue(session.request_intent("check_in"))
        session.update_tracking(face_pos2, result_timestamp=100.1)
        self.assertEqual(session.state, SessionState.TRACKING)
        self.assertIsNone(session.pending_action)

    def test_stale_result_rejected_and_db_error_handled(self):
        session = IntentAttendanceSession(max_stale_sec=1.5)
        face = _make_face(400, 400, 550, 550, "EMP01", "User A")
        session.update_tracking(face, result_timestamp=10.0)
        self.assertTrue(session.request_intent("check_in"))

        # Quá hạn 1.5s -> từ chối
        res_stale = session.confirm(self.db, now=12.0)
        self.assertEqual(res_stale["action"], "rejected")
        self.assertEqual(session.state, SessionState.TRACKING)

        # Lỗi DB -> trả về error, không crash, không kẹt ở PENDING_CONFIRM
        session.update_tracking(face, result_timestamp=20.0)
        session.request_intent("check_in")
        with patch.object(self.db, "check_in", side_effect=RuntimeError("db error")):
            res_err = session.confirm(self.db, now=20.2)
        self.assertEqual(res_err["action"], "error")
        self.assertEqual(session.state, SessionState.TRACKING)

    def test_checkout_without_checkin_and_valid_checkout(self):
        session = IntentAttendanceSession()
        face = _make_face(400, 400, 550, 550, "EMP01", "User A")
        t_in = datetime(2026, 12, 15, 8, 0, 0, tzinfo=TZ_VN)
        t_out = t_in + timedelta(hours=8)

        now_ts = time.time()
        session.update_tracking(face, result_timestamp=now_ts)

        # CHECK_OUT khi chưa CHECK_IN -> bị từ chối
        session.request_intent("check_out")
        res_no_ci = session.confirm(self.db, now=now_ts + 0.1)
        self.assertEqual(res_no_ci["action"], "rejected")

        # CHECK_IN hợp lệ rồi CHECK_OUT hợp lệ
        with patch("core.attendance_db._now_utc", return_value=t_in.astimezone()):
            session.request_intent("check_in")
            res_ci = session.confirm(self.db, now=now_ts + 0.1)
            self.assertEqual(res_ci["action"], "check_in")

        with patch("core.attendance_db._now_utc", return_value=t_out.astimezone()):
            session.request_intent("check_out")
            res_co = session.confirm(self.db, now=now_ts + 0.1)
            self.assertEqual(res_co["action"], "check_out")

    def test_liveness_required_and_not_shared_across_employees(self):
        session = IntentAttendanceSession(require_liveness=True)
        face_a = _make_face(400, 400, 550, 550, "EMP01", "User A")
        face_b = _make_face(400, 400, 550, 550, "EMP02", "User B")

        now_ts = time.time()
        session.update_tracking(face_a, result_timestamp=now_ts)
        # Chưa pass liveness -> không cho request_intent
        self.assertFalse(session.request_intent("check_in"))

        # EMP01 pass liveness -> cho phép request_intent
        session.set_liveness_passed("EMP01", face_a.detected_face.bbox)
        self.assertTrue(session.request_intent("check_in"))

        # Đổi sang EMP02 nhưng liveness vẫn đang là EMP01 -> không cho EMP02 dùng ké
        session.update_tracking(face_b, result_timestamp=now_ts)
        self.assertFalse(session.request_intent("check_in"))

    def test_liveness_continuity_small_movement_vs_different_track(self):
        session = IntentAttendanceSession(min_iou=0.25, require_liveness=True)
        face_1 = _make_face(400, 400, 550, 550, "EMP01", "User A")
        face_small_move = _make_face(410, 405, 560, 555, "EMP01", "User A")  # IoU cao
        face_other_track = _make_face(100, 100, 220, 220, "EMP01", "User A")  # IoU = 0

        now_ts = time.time()
        session.update_tracking(face_1, result_timestamp=now_ts)
        session.set_liveness_passed("EMP01", face_1.detected_face.bbox)

        # Di chuyển nhẹ -> giữ nguyên liveness
        session.update_tracking(face_small_move, result_timestamp=now_ts)
        self.assertEqual(session.liveness_passed_employee_id, "EMP01")
        self.assertTrue(session.request_intent("check_in"))

        # Nhảy sang vị trí khác (IoU = 0) dù cùng employee_id -> hủy PENDING_CONFIRM & xóa liveness
        session.update_tracking(face_other_track, result_timestamp=now_ts)
        self.assertIsNone(session.liveness_passed_employee_id)
        self.assertEqual(session.state, SessionState.TRACKING)
        self.assertFalse(session.request_intent("check_in"))

        # Mất mặt -> xóa liveness
        session.set_liveness_passed("EMP01", face_other_track.detected_face.bbox)
        session.update_tracking(None, result_timestamp=now_ts)
        self.assertIsNone(session.liveness_passed_employee_id)

    def test_stale_capture_timestamp_rejected(self):
        session = IntentAttendanceSession(max_stale_sec=1.5, require_liveness=True)
        face = _make_face(400, 400, 550, 550, "EMP01", "User A")
        capture_ts = 100.0
        session.update_tracking(face, result_timestamp=capture_ts)
        session.set_liveness_passed("EMP01", face.detected_face.bbox)
        self.assertTrue(session.request_intent("check_in"))

        # Dù AI vừa xử lý xong, capture_ts đã cũ hơn 1.5s -> từ chối
        res = session.confirm(self.db, now=102.0)
        self.assertEqual(res["action"], "rejected")

    def test_confirm_liveness_bbox_validation(self):
        session = IntentAttendanceSession(min_iou=0.25, require_liveness=True)
        face = _make_face(400, 400, 550, 550, "EMP01", "User A")
        now_ts = time.time()

        # 1. Thiếu liveness_passed_bbox dù employee_id khớp -> từ chối
        session.update_tracking(face, result_timestamp=now_ts)
        session.set_liveness_passed("EMP01", None)
        self.assertTrue(session.request_intent("check_in"))
        res_missing_bbox = session.confirm(self.db, now=now_ts + 0.1)
        self.assertEqual(res_missing_bbox["action"], "rejected")
        self.assertEqual(session.state, SessionState.TRACKING)

        # 2. liveness_passed_bbox có IoU < min_iou so với selected_face -> từ chối
        session.set_liveness_passed("EMP01", face.detected_face.bbox)
        self.assertTrue(session.request_intent("check_in"))
        session.liveness_passed_bbox = np.array([10, 10, 100, 100], dtype=np.float32)
        res_low_iou = session.confirm(self.db, now=now_ts + 0.1)
        self.assertEqual(res_low_iou["action"], "rejected")

        # 3. Di chuyển nhẹ trong ngưỡng IoU -> cho phép confirm thành công
        face_moved = _make_face(410, 405, 560, 555, "EMP01", "User A")
        session.set_liveness_passed("EMP01", face.detected_face.bbox)
        session.update_tracking(face_moved, result_timestamp=now_ts)
        self.assertTrue(session.request_intent("check_in"))
        res_ok = session.confirm(self.db, now=now_ts + 0.1)
        self.assertEqual(res_ok["action"], "check_in")

    def test_explicit_mode_checkin_checkout_flow(self):
        t_in = datetime(2026, 12, 15, 8, 0, 0, tzinfo=TZ_VN)
        t_out = t_in + timedelta(hours=8)
        face = _make_face(400, 400, 550, 550, "EMP01", "User A")
        now_ts = time.time()

        # 1. Mode check_in: liveness passed -> auto request_intent -> confirm -> DB
        session_in = IntentAttendanceSession(require_liveness=True)
        session_in.update_tracking(face, result_timestamp=now_ts)
        session_in.set_liveness_passed("EMP01", face.detected_face.bbox)
        self.assertTrue(session_in.request_intent("check_in"))
        self.assertEqual(session_in.state, SessionState.PENDING_CONFIRM)
        with patch("core.attendance_db._now_utc", return_value=t_in.astimezone()):
            res_in = session_in.confirm(self.db, now=now_ts + 0.1)
        self.assertEqual(res_in["action"], "check_in")

        # 2. Cancel không ghi DB
        session_in.request_intent("check_out")
        session_in.cancel()
        self.assertEqual(session_in.state, SessionState.TRACKING)

        # 3. Mode check_out: liveness passed -> auto request_intent -> confirm -> DB
        session_out = IntentAttendanceSession(require_liveness=True)
        session_out.update_tracking(face, result_timestamp=now_ts)
        session_out.set_liveness_passed("EMP01", face.detected_face.bbox)
        self.assertTrue(session_out.request_intent("check_out"))
        with patch("core.attendance_db._now_utc", return_value=t_out.astimezone()):
            res_out = session_out.confirm(self.db, now=now_ts + 0.1)
        self.assertEqual(res_out["action"], "check_out")

        # Xác nhận dữ liệu thực tế đã lưu trong SQLite
        rows = self.db.query_records(start_date="2026-12-15", end_date="2026-12-15")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["employee_id"], "EMP01")
        self.assertEqual(rows[0]["check_in_vn"], "08:00:00")
        self.assertEqual(rows[0]["check_out_vn"], "16:00:00")

    def test_attendance_notifications_3s_and_next_employee(self):
        t_in = datetime(2026, 12, 15, 8, 0, 0, tzinfo=TZ_VN)
        t_out = t_in + timedelta(hours=8)
        face_1 = _make_face(400, 400, 550, 550, "EMP01", "Lê Đức Trọng")
        face_2 = _make_face(400, 400, 550, 550, "EMP02", "Nguyễn Thị Hoa")
        notif = AttendanceNotification(duration_sec=3.0)

        # 1. CHECK_IN thành công -> hiện đủ thông tin trong đúng 3 giây
        now_ts = time.time()
        session = IntentAttendanceSession(require_liveness=True)
        session.update_tracking(face_1, result_timestamp=now_ts)
        session.set_liveness_passed("EMP01", face_1.detected_face.bbox)
        session.request_intent("check_in")
        with patch("core.attendance_db._now_utc", return_value=t_in.astimezone()):
            res_in = session.confirm(self.db, now=now_ts + 0.1)

        notif.show_result(res_in, "Lê Đức Trọng", now=100.0)
        self.assertTrue(notif.is_active(102.9))
        self.assertTrue(notif.is_success)
        self.assertEqual(notif.title, "CHẤM CÔNG THÀNH CÔNG")
        self.assertIn("Lê Đức Trọng", notif.detail)
        self.assertIn("CHECK IN", notif.detail)
        self.assertIn("2026-12-15 08:00:00", notif.detail)

        # Sau 3 giây -> tự xóa thông báo
        self.assertTrue(notif.clear_if_expired(103.0))
        self.assertFalse(notif.is_active(103.0))

        # 2. Tiếp tục nhân viên tiếp theo (CHECK_IN) & CHECK_OUT cho EMP01
        session.update_tracking(face_2, result_timestamp=now_ts)
        session.set_liveness_passed("EMP02", face_2.detected_face.bbox)
        session.request_intent("check_in")
        with patch("core.attendance_db._now_utc", return_value=t_in.astimezone()):
            res_2 = session.confirm(self.db, now=now_ts + 0.1)
        self.assertEqual(res_2["action"], "check_in")

        session.update_tracking(face_1, result_timestamp=now_ts)
        session.set_liveness_passed("EMP01", face_1.detected_face.bbox)
        session.request_intent("check_out")
        with patch("core.attendance_db._now_utc", return_value=t_out.astimezone()):
            res_out = session.confirm(self.db, now=now_ts + 0.1)
        notif.show_result(res_out, "Lê Đức Trọng", now=200.0)
        self.assertTrue(notif.is_success)
        self.assertIn("CHECK OUT", notif.detail)
        self.assertIn("2026-12-15 16:00:00", notif.detail)

        # 3. Thất bại -> không bao giờ hiển thị CHẤM CÔNG THÀNH CÔNG
        notif.show_result({"action": "rejected", "message": "Đã check-in hôm nay"}, "Lê Đức Trọng", now=300.0)
        self.assertFalse(notif.is_success)
        self.assertEqual(notif.title, "CHẤM CÔNG THẤT BẠI")
        self.assertIn("Đã check-in hôm nay", notif.detail)


if __name__ == "__main__":
    unittest.main()
