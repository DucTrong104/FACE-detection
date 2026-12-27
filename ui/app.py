"""PySide6 application bootstrap, theme loader, and global exception hook."""

import sys
from pathlib import Path
from typing import List, Optional, Tuple

from loguru import logger
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication

from application.resources.resource_container import ResourceContainer
from application.services.auth_service import AdminAuthService
from ui.components.auth_dialog import AdminAuthDialog
from ui.main_window import MainWindow
from ui.theme.fonts import app_font, load_fonts

_THEME_PATH = Path(__file__).resolve().parent / "theme" / "app.qss"


def load_stylesheet() -> str:
    """Đọc stylesheet chung của ứng dụng."""
    if _THEME_PATH.exists():
        return _THEME_PATH.read_text(encoding="utf-8").replace("@THEME@", _THEME_PATH.parent.as_posix())
    return ""


def install_exception_hook() -> None:
    """Log uncaught exceptions cleanly instead of silent crash."""
    previous_hook = sys.excepthook

    def _hook(exc_type, exc_value, exc_tb):
        logger.opt(exception=(exc_type, exc_value, exc_tb)).error("Unhandled UI exception")
        if previous_hook is not None:
            previous_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = _hook


def create_application(
    argv: Optional[List[str]] = None,
    resources: Optional[ResourceContainer] = None,
    initial_mode: str = "admin",
    auth: Optional[AdminAuthService] = None,
) -> Tuple[QApplication, MainWindow]:
    """Bootstrap QApplication + MainWindow sharing a single ResourceContainer."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(argv if argv is not None else sys.argv)

    app.setApplicationName("HeThongChamCong")
    app.setStyle("Fusion")
    hints = app.styleHints()
    if hasattr(hints, "setColorScheme"):
        hints.setColorScheme(Qt.ColorScheme.Light)  # không để chế độ tối của Windows trộn màu vào
    load_fonts()
    app.setFont(app_font())
    qss = load_stylesheet()
    if qss:
        app.setStyleSheet(qss)

    install_exception_hook()
    container = resources if resources is not None else ResourceContainer()
    window = MainWindow(resources=container, initial_mode=initial_mode, auth=auth)
    app.aboutToQuit.connect(window.shutdown)
    return app, window


def main(argv: Optional[List[str]] = None) -> int:
    """Desktop entry point."""
    auth = AdminAuthService()
    app, window = create_application(argv=argv, auth=auth)
    window.show()
    if not auth.is_configured:
        AdminAuthDialog(auth, parent=window).exec()
    QTimer.singleShot(0, window.start_backend_async)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
