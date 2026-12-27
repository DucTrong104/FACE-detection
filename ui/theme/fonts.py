"""Phông chữ của ứng dụng: Be Vietnam Pro (giấy phép OFL, đi kèm trong thư mục font/)."""

from pathlib import Path

from loguru import logger
from PySide6.QtGui import QFont, QFontDatabase

_FONT_DIR = Path(__file__).resolve().parent / "font"
FAMILY = "Be Vietnam Pro"


def load_fonts() -> None:
    """Nạp phông đi kèm. Thiếu file thì Qt tự dùng Segoe UI."""
    for path in sorted(_FONT_DIR.glob("*.ttf")):
        if QFontDatabase.addApplicationFont(str(path)) < 0:
            logger.warning(f"Không nạp được phông {path.name}")


def app_font(pixel_size: int = 14, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    font = QFont()
    font.setFamilies([FAMILY, "Segoe UI", "Arial"])
    font.setPixelSize(pixel_size)
    font.setWeight(weight)
    return font
