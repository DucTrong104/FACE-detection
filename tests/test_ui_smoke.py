"""Offscreen PySide6 smoke tests for Phase 1 UI foundation."""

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
from ui.admin.pages.placeholders import ADMIN_ROUTES
from ui.app import create_application, load_dark_stylesheet
from ui.components import DataTable, StatCard, StatusBadge


class TestUIFoundationSmoke(unittest.TestCase):
    def test_bootstrap_navigation_theme_and_shutdown(self):
        mock_resources = MagicMock(spec=ResourceContainer)
        mock_resources.is_initialized = False
        mock_resources.camera_owner = None

        app, window = create_application(argv=[], resources=mock_resources, initial_mode="admin")
        try:
            # Theme loaded & applied
            qss = load_dark_stylesheet()
            self.assertIn("#0B1120", qss)
            self.assertTrue(bool(app.styleSheet()))
            self.assertNotIn("OLPAI", window.windowTitle())

            # Single shared ResourceContainer without auto-initializing backend on UI thread
            self.assertIs(window.resources, mock_resources)
            self.assertIs(window.admin_controller.resources, mock_resources)
            self.assertIs(window.kiosk_controller.resources, mock_resources)
            mock_resources.initialize.assert_not_called()

            # Admin navigation across all 6 skeleton routes
            self.assertEqual(window.current_mode, "admin")
            for route_key, _label in ADMIN_ROUTES:
                self.assertTrue(window.admin_window.navigate_to(route_key))
                self.assertEqual(window.admin_window.current_route, route_key)
                self.assertEqual(window.admin_window.sidebar.active_route, route_key)
            self.assertFalse(window.admin_window.navigate_to("nonexistent"))

            # Mode switching between Admin and Kiosk via signals
            window.admin_window.switch_to_kiosk.emit()
            self.assertEqual(window.current_mode, "kiosk")
            self.assertTrue(bool(window.kiosk_window.clock_label.text()))
            window.kiosk_window.switch_to_admin.emit()
            self.assertEqual(window.current_mode, "admin")

            # Shared components smoke check
            card = StatCard("Employees", "0")
            card.set_value("12", "Active")
            table = DataTable(["ID", "Name"])
            table.set_rows([("EMP01", "Nguyen Van A")])
            self.assertEqual(table.rowCount(), 1)
            badge = StatusBadge("OK", level="success")
            self.assertEqual(badge.text(), "OK")
        finally:
            window.close()

        # Idempotent deterministic shutdown
        window.shutdown()
        mock_resources.shutdown.assert_called_once()
        self.assertFalse(window.kiosk_window._clock_timer.isActive())


if __name__ == "__main__":
    unittest.main()
