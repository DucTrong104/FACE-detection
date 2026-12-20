"""
Module vẽ text tiếng Việt lên frame OpenCV bằng Pillow.

OpenCV không hỗ trợ Unicode / tiếng Việt — dùng Pillow để render text
rồi convert lại numpy array BGR cho OpenCV.

Cách dùng:
    from core.font_utils import put_text_vi, put_text_box_vi

    # Vẽ text đơn giản
    frame = put_text_vi(frame, "Nguyễn Văn A", (10, 50), size=20, color=(0,255,0))

    # Vẽ text có nền
    frame = put_text_box_vi(frame, "Chào mừng!", (10, 50), size=22)
"""

import unicodedata
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
from loguru import logger

# Thử các font hỗ trợ tiếng Việt theo thứ tự ưu tiên (Windows & Linux)
_FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/times.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
]

_font_cache: dict = {}          # {size: font}
_unicode_ttf_available: Optional[bool] = None


def strip_vietnamese_diacritics(text: str) -> str:
    """Chuyển chuỗi tiếng Việt có dấu sang ASCII không dấu an toàn khi thiếu font TTF."""
    if not text:
        return text
    mapped = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFKD", mapped)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return ascii_only.encode("ascii", errors="replace").decode("ascii")


def _get_font(size: int = 20):
    """Load PIL font và cache theo size; ghi nhận xem font có hỗ trợ Unicode TTF không."""
    global _unicode_ttf_available
    if size in _font_cache:
        return _font_cache[size]

    try:
        from PIL import ImageFont
        for path in _FONT_CANDIDATES:
            if Path(path).exists():
                font = ImageFont.truetype(path, size)
                _font_cache[size] = font
                _unicode_ttf_available = True
                return font

        if _unicode_ttf_available is not False:
            logger.warning("Không tìm thấy font TTF hệ thống, dùng fallback không dấu để tránh lỗi hiển thị")
        _unicode_ttf_available = False
        font = ImageFont.load_default()
        _font_cache[size] = font
        return font

    except Exception as e:
        logger.error(f"Lỗi load font: {e}")
        _unicode_ttf_available = False
        return None


def put_text_vi(
    frame: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    size: int = 20,
    color: Tuple[int, int, int] = (255, 255, 255),
    bold: bool = False,
) -> np.ndarray:
    """
    Vẽ text tiếng Việt lên frame OpenCV (chỉ chuyển đổi vùng ROI chứa chữ).
    Nếu hệ thống không có font TTF Unicode, tự động chuyển sang ASCII không dấu để không bao giờ crash.
    """
    if not text:
        return frame

    font = _get_font(size)
    render_text = text if _unicode_ttf_available else strip_vietnamese_diacritics(text)

    if font is None or not _unicode_ttf_available:
        # Dùng OpenCV trực tiếp với chuỗi ASCII không dấu và đúng thứ tự màu BGR
        x_cv = max(0, int(pos[0]))
        y_cv = max(size, int(pos[1]) + size)
        cv2.putText(
            frame,
            render_text,
            (x_cv, y_cv),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.4, size / 30.0),
            color,
            1,
            cv2.LINE_AA,
        )
        return frame

    from PIL import Image, ImageDraw

    h_img, w_img = frame.shape[:2]
    x, y = int(pos[0]), int(pos[1])
    left, top, right, bottom = font.getbbox(render_text)
    pad = 8

    x1 = max(0, x + min(0, left) - pad)
    y1 = max(0, y + min(0, top) - pad)
    x2 = min(w_img, x + max(1, right) + pad)
    y2 = min(h_img, y + max(1, bottom) + pad)

    if x1 >= x2 or y1 >= y2:
        return frame

    roi = frame[y1:y2, x1:x2]
    img_pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    rgb = (color[2], color[1], color[0])
    draw.text((x - x1, y - y1), render_text, font=font, fill=rgb)

    roi[:] = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    return frame


def put_text_box_vi(
    frame: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    size: int = 20,
    text_color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Tuple[int, int, int] = (30, 30, 30),
    padding: int = 5,
    alpha: float = 0.75,
) -> np.ndarray:
    """
    Vẽ text tiếng Việt có nền bán trong suốt (đo kích thước trực tiếp từ font đã cache,
    không cấp phát ảnh PIL phụ mỗi frame).
    """
    if not text:
        return frame

    tw, th = measure_text(text, size=size)
    tw = max(1, tw)
    th = max(1, th)

    h, w = frame.shape[:2]
    x = max(0, int(pos[0]))
    y = max(0, int(pos[1]))
    x2 = min(w, x + tw + padding * 2)
    y2 = min(h, y + th + padding * 2)

    if x2 <= x or y2 <= y:
        return frame

    roi = frame[y:y2, x:x2].copy()
    overlay = roi.copy()
    overlay[:] = bg_color
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)
    frame[y:y2, x:x2] = roi

    put_text_vi(frame, text, (x + padding, y + padding), size, text_color)
    return frame


def measure_text(text: str, size: int = 20) -> Tuple[int, int]:
    """Trả về (width, height) của text ở cỡ chữ cho trước từ font đã cache."""
    if not text:
        return 0, 0
    font = _get_font(size)
    render_text = text if _unicode_ttf_available else strip_vietnamese_diacritics(text)
    if font is None or not _unicode_ttf_available:
        (tw, th), _ = cv2.getTextSize(
            render_text, cv2.FONT_HERSHEY_SIMPLEX, max(0.4, size / 30.0), 1
        )
        return tw, th

    left, top, right, bottom = font.getbbox(render_text)
    return right - left, bottom - top
