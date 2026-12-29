"""
Phát hiện thiết bị giả mạo (điện thoại, máy tính bảng/TV, laptop, sách/ảnh) bằng model ONNX nhẹ (YOLOv8n/YOLO11n COCO).

Chỉ quan tâm 4 nhãn COCO liên quan đến phát lại/ảnh in:
  - 62: tv
  - 63: laptop
  - 67: cell phone
  - 73: book

Nếu bounding box của thiết bị chồng lấn lên khuôn mặt đang xét với
IoA = intersection_area / face_area >= threshold (mặc định 0.40),
gắn cờ nghi ngờ giả mạo qua màn hình/ảnh.

Tải model:  python scripts/download_device_detector.py
"""

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from loguru import logger

from core.config import config

TARGET_CLASSES: Dict[int, str] = {
    62: "tv",
    63: "laptop",
    67: "cell phone",
    73: "book",
}


def device_model_path() -> Path:
    return Path(config.MODEL_DIR) / "antispoof" / config.SPOOF_DEVICE_MODEL


@dataclass(frozen=True)
class SpoofDeviceDetection:
    class_id: int
    label: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2 (pixel frame gốc)


def compute_ioa(face_bbox: Sequence[float], device_bbox: Sequence[float]) -> float:
    """Intersection over Face Area (IoA): phần diện tích khuôn mặt bị thiết bị bao trùm."""
    fx1, fy1, fx2, fy2 = (float(v) for v in face_bbox[:4])
    dx1, dy1, dx2, dy2 = (float(v) for v in device_bbox[:4])
    face_area = max(0.0, fx2 - fx1) * max(0.0, fy2 - fy1)
    if face_area <= 0.0:
        return 0.0
    ix1 = max(fx1, dx1)
    iy1 = max(fy1, dy1)
    ix2 = min(fx2, dx2)
    iy2 = min(fy2, dy2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return float(inter / face_area)


def letterbox_rgb(
    frame_bgr: np.ndarray,
    input_size: int = 640,
) -> Tuple[np.ndarray, float, float, float]:
    """Resize giữ tỷ lệ với viền xám 114, trả về (blob_nchw, scale, pad_x, pad_y)."""
    h, w = frame_bgr.shape[:2]
    scale = min(input_size / float(w), input_size / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    pad_x = (input_size - nw) / 2.0
    pad_y = (input_size - nh) / 2.0

    resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    top = int(round(pad_y - 0.1))
    left = int(round(pad_x - 0.1))
    canvas[top:top + nh, left:left + nw] = resized

    rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
    blob = np.transpose(rgb, (2, 0, 1))[None]
    return np.ascontiguousarray(blob), scale, float(left), float(top)


def decode_yolo_detections(
    raw_output: np.ndarray,
    frame_w: int,
    frame_h: int,
    scale: float,
    pad_x: float,
    pad_y: float,
    conf_threshold: float = 0.30,
    nms_iou_threshold: float = 0.45,
    target_classes: Optional[Dict[int, str]] = None,
) -> List[SpoofDeviceDetection]:
    """Giải mã output ONNX chuẩn YOLOv8/YOLO11 COCO `(1, 84, N)` hoặc `(1, N, 84)`."""
    classes = TARGET_CLASSES if target_classes is None else target_classes
    arr = np.asarray(raw_output)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        return []
    # Chuẩn hóa về dạng (num_boxes, 4 + num_classes)
    if arr.shape[0] == 84 and arr.shape[1] != 84:
        arr = arr.T
    elif arr.shape[0] <= 128 and arr.shape[1] > arr.shape[0]:
        arr = arr.T
    if arr.shape[1] < 4 + max(classes.keys(), default=0) + 1:
        return []

    boxes_xywh = arr[:, :4]
    cls_scores = arr[:, 4:]
    target_ids = sorted(classes.keys())
    sub_scores = cls_scores[:, target_ids]
    best_rel_idx = np.argmax(sub_scores, axis=1)
    best_scores = sub_scores[np.arange(sub_scores.shape[0]), best_rel_idx]

    keep = best_scores >= float(conf_threshold)
    if not np.any(keep):
        return []

    sel_xywh = boxes_xywh[keep]
    sel_scores = best_scores[keep]
    sel_cids = [target_ids[int(i)] for i in best_rel_idx[keep]]

    nms_boxes: List[List[float]] = []
    valid_scores: List[float] = []
    valid_cids: List[int] = []
    unscaled_xyxy: List[Tuple[float, float, float, float]] = []
    for (cx, cy, bw, bh), score, cid in zip(sel_xywh, sel_scores, sel_cids):
        x1 = float(np.clip((cx - bw / 2.0 - pad_x) / scale, 0.0, frame_w))
        y1 = float(np.clip((cy - bh / 2.0 - pad_y) / scale, 0.0, frame_h))
        x2 = float(np.clip((cx + bw / 2.0 - pad_x) / scale, 0.0, frame_w))
        y2 = float(np.clip((cy + bh / 2.0 - pad_y) / scale, 0.0, frame_h))
        if x2 <= x1 or y2 <= y1:
            continue
        nms_boxes.append([x1, y1, x2 - x1, y2 - y1])
        valid_scores.append(float(score))
        valid_cids.append(cid)
        unscaled_xyxy.append((x1, y1, x2, y2))

    if not nms_boxes:
        return []

    indices = cv2.dnn.NMSBoxes(
        nms_boxes,
        valid_scores,
        float(conf_threshold),
        float(nms_iou_threshold),
    )
    if len(indices) == 0:
        return []

    results: List[SpoofDeviceDetection] = []
    for raw_i in np.asarray(indices).reshape(-1):
        i = int(raw_i)
        cid = valid_cids[i]
        results.append(
            SpoofDeviceDetection(
                class_id=cid,
                label=classes[cid],
                confidence=valid_scores[i],
                bbox=unscaled_xyxy[i],
            )
        )
    return results


class DeviceSpoofDetector:
    """Phát hiện điện thoại/TV/laptop/sách chồng lấn lên khuôn mặt. `available=False` khi tắt hoặc thiếu model."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        conf_threshold: Optional[float] = None,
        ioa_threshold: Optional[float] = None,
        min_interval_sec: Optional[float] = None,
    ):
        self._model_path = Path(model_path) if model_path is not None else device_model_path()
        self.conf_threshold = (
            float(config.SPOOF_DEVICE_CONF_THRESHOLD) if conf_threshold is None else float(conf_threshold)
        )
        self.ioa_threshold = (
            float(config.SPOOF_DEVICE_IOA_THRESHOLD) if ioa_threshold is None else float(ioa_threshold)
        )
        self.min_interval_sec = (
            float(config.SPOOF_DEVICE_INTERVAL_SEC) if min_interval_sec is None else float(min_interval_sec)
        )
        self._session = None
        self._input_name: str = ""
        self._input_size: int = 640
        self._lock = threading.Lock()
        self._last_run_at: float = -1e9
        self._cached_detections: List[SpoofDeviceDetection] = []

    @property
    def available(self) -> bool:
        return self._session is not None

    def initialize(self) -> bool:
        if self._session is not None:
            return True
        if not config.SPOOF_DEVICE_ENABLED:
            logger.info("Phát hiện thiết bị giả mạo đang TẮT (SPOOF_DEVICE_ENABLED=false).")
            return False
        if not self._model_path.is_file():
            logger.warning(
                f"Chưa có model phát hiện thiết bị tại {self._model_path}; bỏ qua lớp chặn màn hình/điện thoại. "
                f"Chạy: python scripts/download_device_detector.py"
            )
            return False

        import onnxruntime as ort

        # Chạy CPU để không tranh GPU/DirectML với SCRFD và ArcFace.
        sess = ort.InferenceSession(str(self._model_path), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        self._input_name = inp.name
        shape = inp.shape
        if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
            self._input_size = int(shape[2])
        self._session = sess
        logger.success(
            f"Phát hiện thiết bị giả mạo sẵn sàng | model={self._model_path.name} | "
            f"conf={self.conf_threshold:.2f} | ioa={self.ioa_threshold:.2f}"
        )
        return True

    def detect_devices(
        self,
        frame_bgr: np.ndarray,
        now: Optional[float] = None,
        force: bool = False,
    ) -> List[SpoofDeviceDetection]:
        """Chạy YOLOv8n/YOLO11n (có throttle theo `min_interval_sec`)."""
        if self._session is None or frame_bgr is None or frame_bgr.size == 0:
            return []
        cur = time.monotonic() if now is None else float(now)
        with self._lock:
            if not force and self.min_interval_sec > 0.0 and (cur - self._last_run_at) < self.min_interval_sec:
                return list(self._cached_detections)
            h, w = frame_bgr.shape[:2]
            blob, scale, pad_x, pad_y = letterbox_rgb(frame_bgr, input_size=self._input_size)
            raw = self._session.run(None, {self._input_name: blob})[0]
            dets = decode_yolo_detections(
                raw_output=raw,
                frame_w=w,
                frame_h=h,
                scale=scale,
                pad_x=pad_x,
                pad_y=pad_y,
                conf_threshold=self.conf_threshold,
            )
            self._cached_detections = dets
            self._last_run_at = cur
            return list(dets)

    def check_face_overlap(
        self,
        face_bbox: Sequence[float],
        detections: Sequence[SpoofDeviceDetection],
    ) -> Optional[Tuple[SpoofDeviceDetection, float]]:
        """Trả về `(detection, ioa)` nếu thiết bị chồng lấn mặt >= `ioa_threshold`, ngược lại None."""
        best_hit: Optional[Tuple[SpoofDeviceDetection, float]] = None
        for det in detections:
            ioa = compute_ioa(face_bbox, det.bbox)
            if ioa >= self.ioa_threshold:
                if best_hit is None or ioa > best_hit[1]:
                    best_hit = (det, ioa)
        return best_hit
