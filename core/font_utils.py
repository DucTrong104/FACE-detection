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

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
from loguru import logger

# Thử các font hỗ trợ tiếng Việt theo thứ tự ưu tiên
_FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/times.ttf",
    # Linux fallback
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]

_font_cache: dict = {}   # cache theo size để tránh load lại


def _get_font(size: int = 20):
    """Load PIL font, cache theo size."""
    if size in _font_cache:
        return _font_cache[size]

    try:
        from PIL import ImageFont
        for path in _FONT_CANDIDATES:
            if Path(path).exists():
                font = ImageFont.truetype(path, size)
                _font_cache[size] = font
                return font

        # Fallback: PIL default font (không hỗ trợ tiếng Việt nhưng không crash)
        logger.warning("Không tìm thấy font TTF, dùng PIL default font")
        font = ImageFont.load_default()
        _font_cache[size] = font
        return font

    except Exception as e:
        logger.error(f"Lỗi load font: {e}")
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
    Vẽ text tiếng Việt lên frame OpenCV.

    Args:
        frame : BGR numpy array từ OpenCV.
        text  : Chuỗi Unicode, hỗ trợ tiếng Việt.
        pos   : (x, y) góc trên trái của text.
        size  : Cỡ chữ pixel.
        color : Màu BGR.
        bold  : Dùng font bold nếu có.

    Returns:
        Frame đã vẽ text (modify in-place và trả về).
    """
    from PIL import Image, ImageDraw

    font = _get_font(size)
    if font is None:
        # Fallback về cv2 nếu PIL lỗi
        cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                    size / 30, color[::-1], 1, cv2.LINE_AA)
        return frame

    # Convert BGR → RGB cho Pillow
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw    = ImageDraw.Draw(img_pil)

    # Pillow dùng màu RGB
    rgb = (color[2], color[1], color[0])
    draw.text(pos, text, font=font, fill=rgb)

    # Convert RGB → BGR cho OpenCV
    frame[:] = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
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
    Vẽ text tiếng Việt có nền bán trong suốt.

    Args:
        frame      : BGR frame.
        text       : Chuỗi Unicode.
        pos        : (x, y) góc trên trái của box.
        size       : Cỡ chữ.
        text_color : Màu chữ BGR.
        bg_color   : Màu nền BGR.
        padding    : Khoảng cách chữ với viền box.
        alpha      : Độ trong suốt nền (0=trong suốt, 1=đục).

    Returns:
        Frame đã vẽ.
    """
    from PIL import Image, ImageDraw

    font = _get_font(size)
    if font is None:
        return put_text_vi(frame, text, pos, size, text_color)

    # Tính kích thước text
    dummy_img  = Image.new("RGB", (1, 1))
    dummy_draw = ImageDraw.Draw(dummy_img)
    bbox       = dummy_draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]

    x, y   = pos
    x2, y2 = x + tw + padding * 2, y + th + padding * 2
    h, w   = frame.shape[:2]

    # Clamp trong frame
    x2 = min(x2, w - 1)
    y2 = min(y2, h - 1)

    if x2 <= x or y2 <= y:
        return frame

    # Vẽ nền bán trong suốt
    roi     = frame[y:y2, x:x2].copy()
    overlay = roi.copy()
    overlay[:] = bg_color
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)
    frame[y:y2, x:x2] = roi

    # Vẽ text lên trên
    put_text_vi(frame, text, (x + padding, y + padding), size, text_color)
    return frame


def measure_text(text: str, size: int = 20) -> Tuple[int, int]:
    """Trả về (width, height) của text ở cỡ chữ cho trước."""
    from PIL import Image, ImageDraw
    font = _get_font(size)
    if font is None:
        return len(text) * size // 2, size

    dummy = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    bbox  = dummy.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]
