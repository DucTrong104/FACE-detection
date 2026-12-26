"""Unit and offscreen smoke tests for Phase 2 Admin UI."""

import ast
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from application.resources.resource_container import ResourceContainer
from application.services.models import EmployeeSummary, ServiceResult, SystemHealth
from ui.app import create_application


class TestAdminUIPhase2(unittest.TestCase):
    def _make_window(self, initialized: bool = True):
        res = MagicMock(spec=ResourceContainer)
        res.is_initialized = initialized
        res.camera_owner = None
        _app, win = create_application(argv=[], resources=res, initial_mode="admin")
        return res, win

    def test_ui_admin_has_no_direct_core_or_cv2_imports(self):
        admin_dir = BASE_DIR / "ui" / "admin"
        for py_file in admin_dir.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            alias.name.startswith("core") or alias.name == "cv2",
                            f"Forbidden import '{alias.name}' in {py_file}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        node.module.startswith("core") or node.module == "cv2",
                        f"Forbidden from-import '{node.module}' in {py_file}",
                    )

    def test_dashboard_and_employees_handle_qdrant_error(self):
        _res, win = self._make_window(initialized=True)
        try:
            ctrl = win.admin_controller
            ctrl.get_dashboard_summary = lambda target_date=None: ServiceResult.success({
                "date": "2026-12-23",
                "checked_in": 2,
                "not_checked_out": 1,
                "checked_out": 1,
                "total_employees": None,
            })
            ctrl.health_check = lambda: ServiceResult.failure(
                "UNHEALTHY",
                "Qdrant mất kết nối",
                data=SystemHealth(
                    initialized=True,
                    qdrant_ok=False,
                    sqlite_ok=True,
                    models_ok=True,
                    ram_mb=95.0,
                    camera_owner=None,
                ),
            )
            ctrl.list_employees = lambda: ServiceResult.failure(
                "QDRANT_UNAVAILABLE",
                "Qdrant mất kết nối",
            )
            ctrl.query_attendance = lambda **kw: ServiceResult.success({
                "records": [],
                "page": 1,
                "page_size": 50,
                "total_records": 0,
                "total_pages": 1,
            })

            dash = win.admin_window.pages["dashboard"]
            dash.refresh_data()
            self.assertEqual(dash.card_total_emp._value_label.text(), "N/A")
            self.assertIn("Lỗi", dash.badge_qdrant.text())

            emp_page = win.admin_window.pages["employees"]
            emp_page.refresh_data()
            self.assertEqual(emp_page.table.rowCount(), 0)
            self.assertIn("Lỗi", emp_page.badge_count.text())
        finally:
            win.close()

    def test_employees_filter_and_attendance_reports_render(self):
        _res, win = self._make_window(initialized=True)
        try:
            ctrl = win.admin_controller
            ctrl.list_employees = lambda: ServiceResult.success([
                EmployeeSummary("EMP01", "Nguyen Van A", 3, "buffalo_l"),
                EmployeeSummary("EMP02", "Tran Thi B", 2, "buffalo_l"),
            ])
            emp_page = win.admin_window.pages["employees"]
            emp_page.refresh_data()
            self.assertEqual(emp_page.table.rowCount(), 2)
            emp_page.edt_search.setText("EMP02")
            self.assertEqual(emp_page.table.rowCount(), 1)

            sample_payload = ServiceResult.success({
                "records": [
                    {
                        "date": "2026-12-23",
                        "employee_id": "EMP01",
                        "full_name": "Nguyen Van A",
                        "check_in_vn": "08:00:00",
                        "check_out_vn": "17:00:00",
                        "work_duration": "09:00:00",
                        "work_seconds": 32400,
                        "note": "",
                    },
                    {
                        "date": "2026-12-23",
                        "employee_id": "EMP02",
                        "full_name": "Tran Thi B",
                        "check_in_vn": "08:30:00",
                        "check_out_vn": None,
                        "work_duration": "00:00:00",
                        "work_seconds": 0,
                        "note": "",
                    },
                ],
                "page": 1,
                "page_size": 50,
                "total_records": 2,
                "total_pages": 1,
            })

            att_page = win.admin_window.pages["attendance"]
            att_page._on_query_result(sample_payload)
            self.assertEqual(att_page.table.rowCount(), 2)
            att_page.chk_open_only.setChecked(True)
            att_page._on_query_result(sample_payload)
            self.assertEqual(att_page.table.rowCount(), 1)

            rep_page = win.admin_window.pages["reports"]
            rep_page._on_preview_result(sample_payload)
            self.assertEqual(rep_page.card_total._value_label.text(), "2")
            self.assertEqual(rep_page.card_completed._value_label.text(), "1")
            self.assertEqual(rep_page.card_open._value_label.text(), "1")
            self.assertEqual(rep_page.card_hours._value_label.text(), "09:00:00")
        finally:
            win.close()

    def test_start_backend_async_initializes_and_clears_kiosk_error(self):
        import threading
        from PySide6.QtWidgets import QApplication
        from application.workers.kiosk_models import WorkerErrorCode

        res = MagicMock(spec=ResourceContainer)
        res.is_initialized = False
        res.camera_owner = None

        def _do_init():
            res.is_initialized = True

        res.initialize.side_effect = _do_init

        _app, win = create_application(argv=[], resources=res, initial_mode="admin")
        try:
            done_evt = threading.Event()
            win.admin_controller.health_check = lambda: ServiceResult.success(
                SystemHealth(
                    initialized=True,
                    qdrant_ok=True,
                    sqlite_ok=True,
                    models_ok=True,
                    ram_mb=100.0,
                    camera_owner=None,
                )
            )
            win.admin_controller.get_dashboard_summary = lambda target_date=None: ServiceResult.success({
                "date": "2026-12-26",
                "checked_in": 0,
                "not_checked_out": 0,
                "checked_out": 0,
                "total_employees": 0,
            })
            win.admin_controller.query_attendance = lambda **kw: ServiceResult.success({
                "records": [],
                "page": 1,
                "page_size": 15,
                "total_records": 0,
                "total_pages": 1,
            })
            orig_ready = win._on_backend_ready

            def _wrapped_ready(r):
                orig_ready(r)
                done_evt.set()

            win._backend_ready.disconnect(win._on_backend_ready)
            win._backend_ready.connect(_wrapped_ready)
            win.kiosk_controller.refresh_backend_status(error_detail="Backend chưa sẵn sàng")
            self.assertEqual(
                win.kiosk_controller.get_ui_state().backend_error.code,
                WorkerErrorCode.BACKEND_NOT_INITIALIZED,
            )

            win.start_backend_async()
            deadline = __import__("time").monotonic() + 3.0
            while not done_evt.is_set() and __import__("time").monotonic() < deadline:
                QApplication.processEvents()
                __import__("time").sleep(0.01)

            self.assertTrue(done_evt.is_set())
            res.initialize.assert_called_once()
            self.assertIsNone(win.kiosk_controller.get_ui_state().backend_error)
            self.assertEqual(win.admin_window.pages["dashboard"].card_system._value_label.text(), "Sẵn sàng")
        finally:
            win.close()

    def test_register_employee_async_auto_initializes_backend(self):
        import tempfile
        import threading
        import cv2
        import numpy as np
        from application.controllers.admin_controller import AdminController

        res = MagicMock(spec=ResourceContainer)
        res.is_initialized = False
        res.camera_owner = None
        res.initialize.side_effect = lambda: setattr(res, "is_initialized", True)

        ctrl = AdminController(res)
        ctrl.startup = lambda: (res.initialize(), ServiceResult.success(
            SystemHealth(True, True, True, True, 80.0, None)
        ))[1]
        ctrl.register_employee = lambda **kw: ServiceResult.success({"employee_id": kw["employee_id"]})

        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i in range(5):
                p = Path(tmp) / f"face_{i}.png"
                img = np.zeros((32, 32, 3), dtype=np.uint8)
                cv2.imwrite(str(p), img)
                paths.append(str(p))

            got = []
            evt = threading.Event()

            def _cb(r):
                got.append(r)
                evt.set()

            ctrl.register_employee_async("EMP001", "Test User", paths, _cb, min_samples=1)
            self.assertTrue(evt.wait(timeout=5.0))
            self.assertTrue(res.is_initialized)
            self.assertEqual(len(got), 1)
            self.assertTrue(got[0].ok)


if __name__ == "__main__":
    unittest.main()
