"""
Tối ưu tiền xử lý và đánh giá ánh sáng yếu (luma-only) cho pipeline chấm công OLPAI.

Thiết kế:
  - Ước lượng độ sáng nhanh trên kênh Y (YCrCb) ở cả toàn khung hình và vùng khuôn mặt (ROI).
  - Chỉ tăng cường thích ứng nhẹ (gamma mượt + CLAHE giới hạn clip + lọc nhiễu nhẹ khi nhiễu cao)
    khi độ sáng rơi dưới ngưỡng `LOW_LIGHT_LUMA_THRESHOLD`; khung hình đủ sáng được giữ nguyên
    với chi phí gần như bằng 0.
  - Không khuếch đại nhiễu trong bóng tối hoàn toàn (`TOO_DARK`) để bảo toàn chống giả mạo.
  - Không thay đổi đầu vào của ArcFace trừ khi được bật rõ ràng (ArcFace giữ ảnh gốc để bảo toàn
    độ tách biệt nhận diện).
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from core.face_quality import face_sharpness


class LightingCondition(str, Enum):
    """Phân loại điều kiện ánh sáng/chất lượng ảnh phục vụ chẩn đoán và hướng dẫn UI."""

    NORMAL = "normal"
    LOW_LIGHT = "low_light"
    TOO_DARK = "too_dark"
    BLURRY = "blurry"
    GLARE = "glare"


@dataclass(frozen=True)
class FrameLightingMetrics:
    """Chỉ số ánh sáng & chất lượng gọn nhẹ (không chứa pixel thô hay embedding)."""

    ambient_luma: float
    roi_luma: Optional[float] = None
    roi_contrast: Optional[float] = None
    roi_sharpness: Optional[float] = None
    glare_ratio: float = 0.0
    noise_level: float = 0.0
    condition: LightingCondition = LightingCondition.NORMAL
    enhanced: bool = False
    enhanced_luma: Optional[float] = None

    @property
    def effective_luma(self) -> float:
        return self.roi_luma if self.roi_luma is not None else self.ambient_luma


_DEFAULT_LOW_LIGHT_LUMA = 68.0
_DEFAULT_TOO_DARK_LUMA = 18.0
_DEFAULT_TARGET_LUMA = 105.0
_DEFAULT_CLAHE_CLIP = 1.8
_DEFAULT_BLUR_SHARPNESS = 20.0
_DEFAULT_SEVERE_BLUR_SHARPNESS = 6.0
_DEFAULT_GLARE_RATIO = 0.35
_DEFAULT_GLARE_LUMA = 205.0
_DEFAULT_PITCH_BLACK_ENHANCE_FLOOR = 8.0


def _to_luma(bgr: np.ndarray) -> np.ndarray:
    """Trích kênh độ sáng Y (uint8) từ ảnh BGR hoặc ảnh xám."""
    if bgr.ndim == 2:
        return bgr
    if bgr.shape[2] >= 3:
        return cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2YCrCb)[:, :, 0]
    return bgr[:, :, 0]


def _estimate_noise_mad(gray: np.ndarray) -> float:
    """Ước lượng mức nhiễu tần số cao nhanh bằng MAD của bộ lọc thông cao 3x3."""
    if gray.size < 16 or gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    sample = gray[::2, ::2] if min(gray.shape[:2]) >= 64 else gray
    lap = cv2.Laplacian(sample, cv2.CV_32F, ksize=3)
    return float(np.median(np.abs(lap)) * 0.25)


def estimate_ambient_luma(frame_bgr: np.ndarray) -> Tuple[float, float]:
    """
    Ước lượng nhanh (mean_luma, glare_ratio) toàn khung hình bằng lấy mẫu bước nhảy.
    Chi phí < 0.2ms cho khung hình 1280x720.
    """
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return 0.0, 0.0
    h, w = frame_bgr.shape[:2]
    step = 8 if max(h, w) >= 640 else (4 if max(h, w) >= 240 else 1)
    sampled = frame_bgr[::step, ::step]
    if sampled.ndim == 2:
        y = sampled
    elif sampled.shape[2] >= 3:
        # Tính nhanh kênh Y BT.601 gần đúng nguyên không cần cấp phát BGR2YCrCb toàn khung
        b = sampled[:, :, 0].astype(np.uint16)
        g = sampled[:, :, 1].astype(np.uint16)
        r = sampled[:, :, 2].astype(np.uint16)
        y = ((29 * b + 150 * g + 77 * r) >> 8).astype(np.uint8)
    else:
        y = sampled[:, :, 0]
    mean_y = float(y.mean())
    glare_ratio = float(np.mean(y >= 245))
    return mean_y, glare_ratio


def _crop_bbox(frame_bgr: np.ndarray, bbox: Sequence[float]) -> Optional[np.ndarray]:
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w, int(round(float(bbox[0])))))
    y1 = max(0, min(h, int(round(float(bbox[1])))))
    x2 = max(0, min(w, int(round(float(bbox[2])))))
    y2 = max(0, min(h, int(round(float(bbox[3])))))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    roi = frame_bgr[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]
    if max(rh, rw) > 112:
        scale = 112.0 / float(max(rh, rw))
        roi = cv2.resize(roi, (max(4, int(round(rw * scale))), max(4, int(round(rh * scale)))), interpolation=cv2.INTER_AREA)
    return roi


def assess_face_lighting(
    frame_bgr: np.ndarray,
    bbox: Optional[Sequence[float]] = None,
    *,
    ambient_luma: Optional[float] = None,
    ambient_glare: Optional[float] = None,
    low_light_threshold: float = _DEFAULT_LOW_LIGHT_LUMA,
    too_dark_threshold: float = _DEFAULT_TOO_DARK_LUMA,
    blur_threshold: float = _DEFAULT_BLUR_SHARPNESS,
    enhanced: bool = False,
    enhanced_luma: Optional[float] = None,
) -> FrameLightingMetrics:
    """Đánh giá điều kiện ánh sáng, tương phản, chói và độ nét trên khung hình / ROI mặt."""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return FrameLightingMetrics(
            ambient_luma=0.0,
            condition=LightingCondition.TOO_DARK,
        )

    if ambient_luma is None or ambient_glare is None:
        amb_y, amb_glare = estimate_ambient_luma(frame_bgr)
    else:
        amb_y, amb_glare = float(ambient_luma), float(ambient_glare)

    roi_luma: Optional[float] = None
    roi_contrast: Optional[float] = None
    roi_sharp: Optional[float] = None
    glare_ratio = amb_glare
    noise_level = 0.0

    roi = _crop_bbox(frame_bgr, bbox) if bbox is not None else None
    if roi is not None:
        roi_y = _to_luma(roi)
        roi_luma = float(roi_y.mean())
        roi_contrast = float(roi_y.std())
        glare_ratio = float(np.mean(roi_y >= 245))
        noise_level = _estimate_noise_mad(roi_y)
        roi_sharp = face_sharpness(roi_y)

    eff_luma = roi_luma if roi_luma is not None else amb_y

    # Phân loại ưu tiên các điều kiện cản trở nặng trước
    if eff_luma < too_dark_threshold or (
        roi_contrast is not None and roi_contrast < 5.0 and eff_luma < 35.0
    ):
        condition = LightingCondition.TOO_DARK
    elif glare_ratio >= _DEFAULT_GLARE_RATIO and eff_luma >= _DEFAULT_GLARE_LUMA:
        condition = LightingCondition.GLARE
    elif roi_sharp is not None and (
        roi_sharp < _DEFAULT_SEVERE_BLUR_SHARPNESS
        or (roi_sharp < blur_threshold and eff_luma < low_light_threshold)
    ):
        condition = LightingCondition.BLURRY
    elif eff_luma < low_light_threshold:
        condition = LightingCondition.LOW_LIGHT
    else:
        condition = LightingCondition.NORMAL

    return FrameLightingMetrics(
        ambient_luma=round(amb_y, 1),
        roi_luma=round(roi_luma, 1) if roi_luma is not None else None,
        roi_contrast=round(roi_contrast, 1) if roi_contrast is not None else None,
        roi_sharpness=round(roi_sharp, 1) if roi_sharp is not None else None,
        glare_ratio=round(glare_ratio, 3),
        noise_level=round(noise_level, 2),
        condition=condition,
        enhanced=enhanced,
        enhanced_luma=round(enhanced_luma, 1) if enhanced_luma is not None else None,
    )


def enhance_low_light_frame(
    frame_bgr: np.ndarray,
    *,
    luma: Optional[float] = None,
    low_light_threshold: float = _DEFAULT_LOW_LIGHT_LUMA,
    too_dark_threshold: float = _DEFAULT_TOO_DARK_LUMA,
    target_luma: float = _DEFAULT_TARGET_LUMA,
    clahe_clip: float = _DEFAULT_CLAHE_CLIP,
    denoise: bool = True,
) -> Tuple[np.ndarray, bool, float]:
    """
    Tăng cường độ sáng có điều kiện chỉ trên kênh luma (Y trong YCrCb).

    - Nếu `mean_luma >= low_light_threshold`: trả về nguyên ảnh gốc (`enhanced=False`) với chi phí tối thiểu.
    - Nếu khung hình tối đen (`mean_luma < 8.0`): giữ nguyên để tránh khuếch đại nhiễu thành khuôn mặt giả.
    - Trong vùng thiếu sáng: áp dụng adaptive gamma mượt + CLAHE clip nhẹ (pha trộn có kiểm soát)
      và làm mịn nhẹ kênh Y khi nhiễu cảm biến cao.

    Returns:
        (output_bgr, was_enhanced, output_luma)
    """
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return frame_bgr, False, 0.0

    mean_y = float(luma) if luma is not None else estimate_ambient_luma(frame_bgr)[0]
    if mean_y >= low_light_threshold:
        return frame_bgr, False, mean_y

    # Ngưỡng chặn tối đen hoàn toàn (không bịa chi tiết từ khung hình đen)
    pitch_floor = min(_DEFAULT_PITCH_BLACK_ENHANCE_FLOOR, max(4.0, too_dark_threshold * 0.45))
    if mean_y < pitch_floor:
        return frame_bgr, False, mean_y

    if frame_bgr.ndim == 2:
        y = frame_bgr
        ycrcb = None
    else:
        ycrcb = cv2.cvtColor(frame_bgr[:, :, :3], cv2.COLOR_BGR2YCrCb)
        y = ycrcb[:, :, 0]

    # Hệ số cường độ mượt [0..1]: càng tối gần ngưỡng càng chuyển tiếp êm, không giật cục
    span = max(1.0, low_light_threshold - max(too_dark_threshold, 15.0))
    strength = float(np.clip((low_light_threshold - mean_y) / span, 0.15, 1.0))

    # Mục tiêu luma êm dịu để tránh cháy sáng cục bộ
    eff_target = mean_y + (max(target_luma, mean_y) - mean_y) * (0.45 + 0.55 * strength)
    eff_target = float(np.clip(eff_target, mean_y + 2.0, 145.0))
    gamma = float(
        np.clip(
            np.log(eff_target / 255.0) / np.log(max(mean_y, pitch_floor) / 255.0),
            0.45,
            0.96,
        )
    )

    lut = np.empty(256, dtype=np.uint8)
    idx = np.arange(256, dtype=np.float32) / 255.0
    lut[:] = np.clip((idx ** gamma) * 255.0, 0.0, 255.0).astype(np.uint8)
    y_gamma = cv2.LUT(y, lut)

    # CLAHE nhẹ giới hạn clipLimit và pha trộn cùng y_gamma để giữ tương phản tự nhiên
    bounded_clip = float(np.clip(clahe_clip, 1.0, 2.5))
    clahe = cv2.createCLAHE(clipLimit=bounded_clip, tileGridSize=(8, 8))
    y_clahe = clahe.apply(y_gamma)
    clahe_weight = 0.25 + 0.20 * strength  # tối đa 0.45 để không khuếch đại hạt nhiễu
    y_out = cv2.addWeighted(y_gamma, 1.0 - clahe_weight, y_clahe, clahe_weight, 0)

    # Giảm nhiễu nhẹ chỉ khi mức nhiễu cảm biến thực sự cao
    if denoise:
        noise = _estimate_noise_mad(y_out)
        if noise > 12.0:
            y_smooth = cv2.GaussianBlur(y_out, (3, 3), 0.7)
            y_out = cv2.addWeighted(y_out, 0.65, y_smooth, 0.35, 0)

    out_luma = float(y_out[::4, ::4].mean()) if min(y_out.shape[:2]) >= 64 else float(y_out.mean())

    if ycrcb is None:
        return y_out, True, out_luma

    ycrcb[:, :, 0] = y_out
    enhanced_bgr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    return enhanced_bgr, True, out_luma
