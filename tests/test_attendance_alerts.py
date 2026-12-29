"""Gắn cờ lượt chấm công đáng ngờ, lưu ảnh và trang Cảnh báo."""

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from application.controllers.admin_controller import AdminController
from application.controllers.kiosk_controller import KioskController
from application.services.models import ServiceResult
from application.workers.kiosk_models import CameraState
from core.attendance_alerts import FAKE, REPEATED_FAILURE, UNKNOWN_FACE, AlertStore, SuspicionMonitor, Suspicion
from core.attendance_db import AttendanceDB
from core.face_detector import DetectedFace
from core.liveness import ChallengeType
from core.pipeline import FrameResult, RecognitionResult, RecognitionStatus
from ui.admin.main_window import AdminWindow

FRAME = np.full((720, 1280, 3), 128, np.uint8)


def fail_times(mon, n, start=0.0, step=10.0, emp="E1"):
    flags = []
    for i in range(n):
        t = start + i * step
        flags.append(mon.observe(t, emp, failed=True))
        flags.append(mon.observe(t + 0.5, emp, failed=True))  # thông báo thất bại còn hiện: không đếm lại
        flags.append(mon.observe(t + 2, emp))
    return [f for f in flags if f]


def test_flag_only_after_more_than_three_failures():
    mon = SuspicionMonitor(3)
    assert fail_times(mon, 3) == []
    flags = fail_times(mon, 1, start=40)
    assert [(f.kind, f.employee_id, f.failures) for f in flags] == [(REPEATED_FAILURE, "E1", 4)]


def test_failures_are_per_person_forgotten_on_success_and_with_time():
    mon = SuspicionMonitor(3)
    assert fail_times(mon, 3) == [] and fail_times(mon, 3, start=50, emp="E2") == []
    mon.clear("E1")
    assert fail_times(mon, 3, start=100) == []
    assert fail_times(mon, 1, start=2000, emp="E2") == []


def scores(mon, value, seconds, start=0.0):
    return [f for i in range(int(seconds * 20)) if (f := mon.observe(start + i / 20, "E1", real_score=value))]


def test_low_real_score_is_flagged_once_per_minute():
    mon = SuspicionMonitor(3)
    assert scores(mon, 0.1, 1.2) == []
    assert [f.kind for f in scores(mon, 0.1, 20, start=1.2)] == [FAKE]
    assert len(scores(mon, 0.1, 60, start=21.2)) == 1


def test_real_face_is_not_flagged():
    mon = SuspicionMonitor(3)
    assert scores(mon, 0.9, 30) == []


def test_unknown_face_needs_more_than_three_tries_by_the_same_visit():
    mon = SuspicionMonitor(3)
    first = [f for i in range(190) if (f := mon.observe(i / 10, unknown=True))]
    assert first == []
    flags = [f for i in range(190, 230) if (f := mon.observe(i / 10, unknown=True))]
    assert [f.kind for f in flags] == [UNKNOWN_FACE]
    # người lạ khác bước vào sau khi khung hình trống: đếm lại từ đầu
    assert not [f for i in range(190) if (f := mon.observe(100 + i / 10, unknown=True))]
    assert not [f for i in range(100) if (f := mon.observe(200 + i / 10, unknown=True))]


def test_store_keeps_photo_and_purges_old_ones(tmp_path):
    store = AlertStore(str(tmp_path / "a.db"), keep_days=30)
    store.add(Suspicion(FAKE, "E1", "Đỗ Ân", real_score=0.1), FRAME, now=datetime.now(timezone.utc) - timedelta(days=31))
    new = store.add(Suspicion(UNKNOWN_FACE, failures=4), FRAME)
    store.add(Suspicion(FAKE, "E1"), None)
    assert len(list((tmp_path / "alerts").iterdir())) == 2
    store.purge()
    assert len(list((tmp_path / "alerts").iterdir())) == 1
    assert store.count_unseen() == 2
    store.mark_seen(new)
    assert store.count_unseen() == 1
    store.delete(new)
    assert list((tmp_path / "alerts").iterdir()) == []
    assert store.list()[0]["image_path"] is None


@pytest.fixture
def resources(tmp_path):
    res = MagicMock()
    res.db = AttendanceDB(str(tmp_path / "a.db"), sync_enabled=False)
    res.sync = None
    res.is_initialized = True
    return res


def face(emp="E1", yaw=0.0, real=0.95):
    lm = np.array([[600, 340], [680, 340], [640 + 80 * yaw, 390], [610, 440], [670, 440]], np.float32)
    return RecognitionResult(
        status=RecognitionStatus.RECOGNIZED if emp else RecognitionStatus.UNKNOWN,
        detected_face=DetectedFace(bbox=np.array([540, 250, 740, 490]), landmarks=lm, score=0.9,
                                   face_image=np.zeros((4, 4, 3), np.uint8)),
        embedding=None,
        match=SimpleNamespace(employee_id=emp, full_name=f"Tên {emp}", similarity=0.9, payload={}) if emp else None,
        processing_time_ms=1.0,
        real_score=real if emp else None,
    )


class Kiosk:
    def __init__(self, resources):
        self.ctrl = KioskController(resources, auto_attendance=True, require_liveness=True, liveness_timeout_sec=5)
        self.ctrl._on_camera_state_change(CameraState.RUNNING)
        self.t, self.seq = 1000.0, 0

    def feed(self, item, seconds):
        for _ in range(int(seconds * 10)):
            self.t += 0.1
            self.seq += 1
            res = ServiceResult.success(FrameResult(results=[item], frame_time_ms=1.0, face_count=1))
            pkt = self.ctrl.recognition_worker.evaluate_service_result(res, 1280, 720, self.t, self.seq, now=self.t)
            pkt.frame = FRAME
            with patch("application.controllers.kiosk_controller.time.time", return_value=self.t):
                self.ctrl.handle_recognition_packet(pkt, now=self.t)
                if self.ctrl._submit_thread is not None:
                    self.ctrl._submit_thread.join(5)

    def alerts(self):
        return self.ctrl.alerts.list().data


def test_held_up_photo_is_flagged_with_picture(resources):
    kiosk = Kiosk(resources)
    kiosk.feed(face(real=0.1), 3)
    (alert,) = kiosk.alerts()
    assert (alert["kind"], alert["employee_id"], alert["full_name"]) == (FAKE, "E1", "Tên E1")
    assert Path(alert["image_path"]).stat().st_size > 0
    assert resources.db.get_today() == []


def test_fourth_timeout_is_flagged(resources):
    kiosk = Kiosk(resources)
    kiosk.feed(face(), 19.5)
    assert kiosk.alerts() == []
    kiosk.feed(face(), 10)
    assert [a["kind"] for a in kiosk.alerts()] == [REPEATED_FAILURE]


def test_normal_attendance_leaves_no_alert(resources):
    kiosk = Kiosk(resources)
    with patch("core.liveness.random.choice", return_value=ChallengeType.TURN_LEFT):
        kiosk.feed(face(), 2)
        kiosk.feed(face(yaw=0.3), 0.3)
        kiosk.feed(face(), 60)
    assert len(resources.db.get_today()) == 1
    assert kiosk.alerts() == []


def test_admin_page_shows_marks_and_deletes(resources):
    app = QApplication.instance() or QApplication([])
    ctrl = AdminController(resources)
    ctrl.alerts.record(Suspicion(FAKE, "E1", "Đỗ Ân", real_score=0.12), FRAME)
    ctrl.alerts.record(Suspicion(UNKNOWN_FACE, failures=4), FRAME)
    win = AdminWindow(ctrl)
    try:
        win.navigate_to("alerts")
        page = win.pages["alerts"]
        assert page.table.rowCount() == 2
        assert page.table.item(0, 1).text() == "Không nhận ra"
        nav = win.sidebar._buttons["alerts"]
        assert nav.text() == "Cảnh báo (2)"
        page.btn_seen.click()
        assert nav.text() == "Cảnh báo (1)"
        with patch("ui.admin.pages.alerts_page.show_confirm", return_value=True):
            page.btn_delete.click()
        assert page.table.rowCount() == 1
        page.btn_seen.click()
        assert nav.text() == "Cảnh báo"
        app.processEvents()
    finally:
        win.close()
