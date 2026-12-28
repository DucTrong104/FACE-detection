"""
Script test nhận diện khuôn mặt real-time từ camera hoặc ảnh tĩnh.

Chế độ:
  1. Camera real-time  : đọc từ webcam, nhận diện liên tục
  2. Ảnh tĩnh         : nhận diện một file ảnh rồi thoát
  3. Benchmark        : đo tốc độ xử lý và độ chính xác trên tập ảnh test

Phím tắt khi chạy camera:
  Q / ESC   : thoát
  S         : lưu screenshot
  A         : hiển thị ảnh aligned face (112x112 sau căn chỉnh ArcFace)
  I         : toggle thông tin chi tiết (similarity, thời gian xử lý)
  R         : reset bộ đếm thống kê

Cách dùng:
  # Camera real-time
  python scripts/test_camera.py

  # Ảnh tĩnh
  python scripts/test_camera.py --image data/test_images/test.jpg

  # Benchmark trên thư mục ảnh
  python scripts/test_camera.py --benchmark --folder data/test_images
"""

import sys
import os
import argparse
import time
import threading
from datetime import datetime
from pathlib import Path
from collections import defaultdict, deque
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
from loguru import logger

from core.pipeline import FaceRecognitionPipeline, RecognitionStatus, FrameResult
from core.vector_store import VectorStoreUnavailableError
from core.config import config
from core.attendance_db import AttendanceDB
from core.face_detector import FaceDetector
from core.font_utils import put_text_vi, put_text_box_vi, measure_text
from core.liveness import LivenessChallenge
from core.attendance_session import (
    AttendanceNotification,
    IntentAttendanceSession,
    PriorityZoneSelector,
    SessionState,
    get_priority_zone_rect,
)


# ------------------------------------------------------------------
# Cấu hình logger
# ------------------------------------------------------------------
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
    level="INFO",
)
logger.add(
    str(Path(config.LOGS_DIR) / "test_camera_{time:YYYY-MM-DD}.log"),
    rotation="1 day",
    retention="7 days",
    level="DEBUG",
)


# ------------------------------------------------------------------
# Lớp thống kê real-time
# ------------------------------------------------------------------

class RecognitionStats:
    """
    Theo dõi thống kê nhận diện theo cửa sổ trượt (sliding window).
    Dùng để tính FAR/FRR proxy trong khi chạy camera.
    """

    def __init__(self, window_size: int = 100):
        self.window_size = window_size

        # Bộ đếm tổng
        self.total_frames     = 0
        self.total_faces      = 0
        self.recognized       = 0
        self.unknown          = 0
        self.low_quality      = 0
        self.ambiguous        = 0
        self.errors           = 0

        # Lịch sử similarity score (sliding window)
        self._similarity_window: deque = deque(maxlen=window_size)

        # Lịch sử thời gian xử lý (ms)
        self._latency_window: deque = deque(maxlen=window_size)

        # Đếm theo nhân viên: {employee_id: count}
        self._employee_counts: dict = defaultdict(int)

        self._start_time = time.time()

    def update(self, frame_result: FrameResult) -> None:
        self.total_frames += 1
        self.total_faces  += frame_result.face_count
        self._latency_window.append(frame_result.frame_time_ms)

        for res in frame_result.results:
            if res.status == RecognitionStatus.RECOGNIZED:
                self.recognized += 1
                self._similarity_window.append(res.similarity)
                self._employee_counts[res.employee_id] += 1
            elif res.status == RecognitionStatus.UNKNOWN:
                self.unknown += 1
            elif res.status == RecognitionStatus.LOW_QUALITY:
                self.low_quality += 1
            elif res.status == RecognitionStatus.AMBIGUOUS:
                self.ambiguous += 1
            else:
                self.errors += 1

    def reset(self) -> None:
        self.__init__(self.window_size)

    @property
    def avg_similarity(self) -> float:
        if not self._similarity_window:
            return 0.0
        return float(np.mean(list(self._similarity_window)))

    @property
    def avg_latency_ms(self) -> float:
        if not self._latency_window:
            return 0.0
        return float(np.mean(list(self._latency_window)))

    @property
    def fps(self) -> float:
        if self.avg_latency_ms == 0:
            return 0.0
        return 1000.0 / self.avg_latency_ms

    @property
    def recognition_rate(self) -> float:
        """Tỷ lệ nhận diện thành công / tổng khuôn mặt phát hiện."""
        if self.total_faces == 0:
            return 0.0
        return self.recognized / self.total_faces * 100

    @property
    def elapsed_seconds(self) -> float:
        return time.time() - self._start_time

    def summary(self) -> dict:
        return {
            "total_frames"      : self.total_frames,
            "total_faces"       : self.total_faces,
            "recognized"        : self.recognized,
            "unknown"           : self.unknown,
            "low_quality"       : self.low_quality,
            "ambiguous"         : self.ambiguous,
            "recognition_rate"  : f"{self.recognition_rate:.1f}%",
            "avg_similarity"    : f"{self.avg_similarity:.3f}",
            "avg_latency_ms"    : f"{self.avg_latency_ms:.1f}ms",
            "fps"               : f"{self.fps:.1f}",
            "elapsed_sec"       : f"{self.elapsed_seconds:.0f}s",
        }


# ------------------------------------------------------------------
# Vẽ overlay thông tin chi tiết
# ------------------------------------------------------------------

def draw_stats_overlay(
    frame: np.ndarray,
    stats: RecognitionStats,
    show_detail: bool = True,
) -> np.ndarray:
    """Vẽ panel thống kê góc dưới phải."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    lines = [
        f"FPS:        {stats.fps:.1f}",
        f"Latency:    {stats.avg_latency_ms:.0f}ms",
        f"Faces:      {stats.total_faces}",
        f"Recognized: {stats.recognized}",
        f"Unknown:    {stats.unknown}",
        f"Rate:       {stats.recognition_rate:.1f}%",
    ]

    if show_detail:
        lines += [
            f"Avg Sim:    {stats.avg_similarity:.3f}",
            f"LowQuality: {stats.low_quality}",
            f"Ambiguous:  {stats.ambiguous}",
            f"Threshold:  {config.SIMILARITY_THRESHOLD}",
        ]

    # Nền bán trong suốt
    panel_w = 210
    panel_h = len(lines) * 20 + 16
    x0 = w - panel_w - 8
    y0 = h - panel_h - 8

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (w - 8, h - 8), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    for i, line in enumerate(lines):
        cv2.putText(
            frame, line,
            (x0 + 6, y0 + 16 + i * 20),
            font, 0.45, (200, 200, 200), 1, cv2.LINE_AA,
        )

    return frame


def draw_aligned_faces(
    frame: np.ndarray,
    frame_result: FrameResult,
) -> np.ndarray:
    """
    Vẽ ảnh khuôn mặt đã align (112x112) lên góc trên phải.
    Giúp debug xem căn chỉnh có đúng không.
    """
    h, w = frame.shape[:2]
    thumb_size = 80
    margin = 8
    x_offset = w - thumb_size - margin

    for i, res in enumerate(frame_result.results):
        if res.aligned_face is None:
            continue

        y_offset = margin + i * (thumb_size + margin)
        if y_offset + thumb_size > h:
            break

        # Resize 112x112 → 80x80
        thumb = cv2.resize(res.aligned_face, (thumb_size, thumb_size))

        # Viền màu theo trạng thái
        color = res.label_color
        cv2.rectangle(
            frame,
            (x_offset - 2, y_offset - 2),
            (x_offset + thumb_size + 2, y_offset + thumb_size + 2),
            color, 2,
        )
        frame[y_offset:y_offset + thumb_size, x_offset:x_offset + thumb_size] = thumb

    return frame


# ------------------------------------------------------------------
# Vẽ nhãn gần đúng cho khuôn mặt Unknown / Ambiguous
# ------------------------------------------------------------------

def draw_best_guess_labels(
    frame: np.ndarray,
    frame_result: "FrameResult",
    pipeline: "FaceRecognitionPipeline",
) -> np.ndarray:
    """
    Với các khuôn mặt không nhận diện được chính xác (Unknown/Ambiguous),
    tìm ứng viên gần nhất trong database và hiển thị kèm độ tin cậy.

    Hiển thị dưới bounding box dạng:
        ? Nguyen Van A  42%
    Màu vàng để phân biệt với kết quả chắc chắn (xanh lá).
    """
    font       = cv2.FONT_HERSHEY_SIMPLEX
    COLOR_GUESS = (0, 215, 255)   # vàng cam — "gần đúng"
    COLOR_BG    = (30, 30, 30)    # nền tối

    for res in frame_result.results:
        # Chỉ xử lý những khuôn mặt không nhận diện được
        if res.status.value not in ("unknown", "ambiguous"):
            continue

        # Không có embedding thì bỏ qua
        if res.embedding is None:
            continue

        # Tìm ứng viên tốt nhất không dùng threshold
        try:
            candidates = pipeline.store.search(
                res.embedding,
                top_k=1,
                score_threshold=0.0,   # lấy tất cả, kể cả dưới ngưỡng
            )
        except VectorStoreUnavailableError:
            continue

        if not candidates:
            continue

        best = candidates[0]

        # Chỉ hiển thị nếu similarity đủ để có nghĩa (> 0.15)
        if best.similarity < 0.15:
            continue

        # Tính % độ tin cậy: map similarity [0, threshold] → [0%, 99%]
        # Dùng threshold làm mốc 100% để người dùng hiểu rõ
        confidence_pct = int(best.similarity / config.SIMILARITY_THRESHOLD * 100)
        confidence_pct = min(confidence_pct, 99)  # không bao giờ hiện 100% khi Unknown

        label = f"? {best.full_name}  {confidence_pct}%"

        x1, y1, x2, y2 = res.detected_face.bbox

        # Vẽ nền cho text bên dưới bbox
        (tw, th), _ = cv2.getTextSize(label, font, 0.55, 1)
        cv2.rectangle(
            frame,
            (x1, y2 + 2),
            (x1 + tw + 8, y2 + th + 12),
            COLOR_BG, -1,
        )
        cv2.putText(
            frame, label,
            (x1 + 4, y2 + th + 6),
            font, 0.55, COLOR_GUESS, 1, cv2.LINE_AA,
        )

    return frame


# ------------------------------------------------------------------
# Vẽ overlay kết quả chấm công
# ------------------------------------------------------------------

_attendance_overlay: Dict[str, Any] = {}


def draw_attendance_overlay(frame: np.ndarray) -> np.ndarray:
    """
    Vẽ thông báo check-in / check-out ở giữa dưới màn hình.
    Hiển thị 4 giây rồi mờ dần.
    """
    import time
    now   = time.time()
    h, w  = frame.shape[:2]
    y_base = h - 20

    expired = [k for k, v in _attendance_overlay.items() if v["expire"] < now]
    for k in expired:
        del _attendance_overlay[k]

    for emp_id, item in list(_attendance_overlay.items()):
        result  = item["result"]
        action  = result.get("action", "")
        name    = item["name"]
        remaining = item["expire"] - now
        alpha   = min(1.0, remaining / 1.0)

        if action == "check_in":
            line1 = f"✓ VÀO LÀM: {name}"
            line2 = f"Giờ vào: {result['check_in_vn']}"
            color = (0, 220, 80)
        elif action == "check_out":
            line1 = f"✓ RA VỀ: {name}"
            line2 = (
                f"Vào: {result['check_in_vn']}  "
                f"Ra: {result['check_out_vn']}  "
                f"Làm: {result['work_duration']}"
            )
            color = (0, 180, 255)
        else:
            continue

        tw1, th1 = measure_text(line1, 24)
        tw2, th2 = measure_text(line2, 19)
        box_w    = max(tw1, tw2) + 24
        box_h    = th1 + th2 + 22
        bx       = (w - box_w) // 2
        by       = y_base - box_h - 10

        overlay = frame.copy()
        cv2.rectangle(overlay, (bx, by), (bx + box_w, by + box_h), (15, 15, 15), -1)
        cv2.rectangle(overlay, (bx, by), (bx + box_w, by + box_h), color, 2)
        cv2.addWeighted(overlay, alpha * 0.88, frame, 1 - alpha * 0.88, 0, frame)

        put_text_vi(frame, line1, (bx + 12, by + 5),        size=24, color=color)
        put_text_vi(frame, line2, (bx + 12, by + th1 + 12), size=19, color=(220, 220, 220))

        y_base = by - 5

    return frame


def mirror_bbox_x(bbox: np.ndarray, frame_w: int) -> np.ndarray:
    """Chuyển tọa độ bbox [x1, y1, x2, y2] từ ảnh gốc sang ảnh lật ngang (mirror)."""
    x1, y1, x2, y2 = bbox
    nx1 = max(0.0, float(frame_w) - float(x2))
    nx2 = min(float(frame_w), float(frame_w) - float(x1))
    return np.array([nx1, float(y1), nx2, float(y2)], dtype=bbox.dtype)


def mirror_frame_result(frame_result: FrameResult, frame_w: int) -> FrameResult:
    """Tạo bản sao FrameResult với tọa độ đã lật ngang để vẽ lên khung hình hiển thị."""
    mirrored_results = []
    for res in frame_result.results:
        face = res.detected_face
        mirrored_landmarks = face.landmarks.copy()
        if mirrored_landmarks.size > 0:
            mirrored_landmarks[:, 0] = float(frame_w) - mirrored_landmarks[:, 0]
        mirrored_face = replace(
            face,
            bbox=mirror_bbox_x(face.bbox, frame_w),
            landmarks=mirrored_landmarks,
        )
        mirrored_results.append(replace(res, detected_face=mirrored_face))
    return replace(frame_result, results=mirrored_results)


def process_recognition_step(
    selector: PriorityZoneSelector,
    session: IntentAttendanceSession,
    liveness: LivenessChallenge,
    all_results: List[Any],
    frame_w: int,
    frame_h: int,
    result_timestamp: Optional[float],
    prev_liveness_passed: bool,
    prev_liveness_prompt: Optional[str],
    now: Optional[float] = None,
) -> Tuple[Optional[Any], bool, Optional[str], bool]:
    """
    Cập nhật selector, tracking session và liveness cho một kết quả AI mới.
    Khi `selected_face is None` nhưng `selector.selected_id` vẫn còn (đang trong `grace_frames`),
    giữ nguyên trạng thái liveness/session để không reset khi mất mặt thoáng qua 1 vài frame.
    """
    selected_face = selector.select(all_results, frame_w, frame_h)
    grace_holding = selected_face is None and selector.selected_id is not None

    if grace_holding:
        logger.debug(
            f"Grace hold active | selected_id={selector.selected_id} "
            f"| missing={selector._missing_count}/{selector.grace_frames}"
        )
        return None, prev_liveness_passed, prev_liveness_prompt, True

    session.update_tracking(selected_face, result_timestamp=result_timestamp)

    if selected_face is None:
        if liveness.employee_id is not None:
            logger.debug(f"Liveness reset | reason=no_selected_face | prev_emp={liveness.employee_id}")
        liveness.reset()
        return None, False, None, False

    if (
        liveness.employee_id != selected_face.employee_id
        or (liveness.passed and session.liveness_passed_employee_id != selected_face.employee_id)
    ):
        logger.debug(
            f"Liveness reset | reason=emp_switch_or_continuity_lost "
            f"| prev_emp={liveness.employee_id} | cur_emp={selected_face.employee_id}"
        )
        liveness.reset()
        prev_liveness_passed = False
        prev_liveness_prompt = None

    prev_challenge = liveness.challenge
    prev_passed = liveness.passed
    t_liv = time.perf_counter()
    liveness_state = liveness.update(
        selected_face.employee_id,
        selected_face.detected_face.landmarks,
        selected_face.detected_face.bbox,
        frame_h,
        now=now,
        real_score=getattr(selected_face, "real_score", None),
        lighting_condition=getattr(selected_face, "lighting_condition", None),
        roi_luma=getattr(selected_face, "roi_luma", None),
    )
    liv_ms = (time.perf_counter() - t_liv) * 1000
    liveness_passed = prev_liveness_passed
    liveness_prompt = prev_liveness_prompt
    if liveness_state is not None:
        logger.debug(
            f"Liveness update | emp={selected_face.employee_id} "
            f"| passed={liveness_state.passed} | dt={liv_ms:.2f}ms"
        )
        if prev_challenge is None:
            logger.debug(
                f"Liveness started | emp={selected_face.employee_id} | challenge={liveness_state.challenge.value}"
            )
        if liveness_state.timed_out:
            logger.debug(f"Liveness failed (timeout) | emp={selected_face.employee_id}")
        elif liveness_state.passed and not prev_passed:
            logger.debug(
                f"Liveness passed | emp={selected_face.employee_id} | challenge={liveness_state.challenge.value}"
            )
        liveness_passed = liveness_state.passed
        session.set_liveness_passed(
            selected_face.employee_id if liveness_passed else None,
            selected_face.detected_face.bbox if liveness_passed else None,
        )
        liveness_prompt = None if liveness_passed else liveness_state.prompt

    return selected_face, liveness_passed, liveness_prompt, False


# ------------------------------------------------------------------
# Chế độ 1: Camera real-time
# ------------------------------------------------------------------

def run_camera(pipeline: FaceRecognitionPipeline, attendance_mode: str = "auto") -> None:
    """Chạy nhận diện real-time từ camera."""

    db = AttendanceDB()   # ← khởi tạo database chấm công

    cap = cv2.VideoCapture(config.CAMERA_SOURCE)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # giảm độ trễ buffer

    if not cap.isOpened():
        logger.error(f"Không mở được camera: {config.CAMERA_SOURCE}")
        sys.exit(1)

    logger.info(
        f"Camera sẵn sàng | mode={attendance_mode} | "
        "Q: thoát | 1/I: Check-in | 2/O: Check-out | Y/Enter: Xác nhận | N/ESC: Hủy"
    )

    stats = RecognitionStats(window_size=200)
    show_aligned = False
    show_detail  = True
    screenshot_dir = Path(config.LOGS_DIR) / "screenshots"
    screenshot_dir.mkdir(parents=True, exist_ok=True)

    window_name = "Face Recognition — SCRFD + ArcFace + Qdrant"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # --- Tách luồng: Main Thread (Camera/UI) + Worker Thread (GPU + Qdrant + DB) ---
    frame_lock = threading.Lock()
    result_lock = threading.Lock()
    new_frame_event = threading.Event()
    stop_event = threading.Event()

    shared_state = {
        "pending_frame": None,
        "latest_result": None,
        "latest_result_ts": None,
        "latest_result_seq": 0,
    }

    def _ai_worker():
        consecutive_errors = 0
        max_consecutive_errors = 10

        while not stop_event.is_set():
            if not new_frame_event.wait(timeout=0.1):
                continue
            new_frame_event.clear()

            with frame_lock:
                pending = shared_state["pending_frame"]
                shared_state["pending_frame"] = None

            if pending is None:
                continue
            work_frame, work_ts = pending

            try:
                res = pipeline.process_frame(work_frame)
                stats.update(res)

                with result_lock:
                    shared_state["latest_result"] = res
                    shared_state["latest_result_ts"] = work_ts
                    shared_state["latest_result_seq"] += 1
                consecutive_errors = 0
            except Exception as exc:
                consecutive_errors += 1
                logger.exception(f"Lỗi trong luồng xử lý AI ({consecutive_errors}/{max_consecutive_errors}): {exc}")
                if consecutive_errors >= max_consecutive_errors:
                    logger.error("Quá nhiều lỗi liên tiếp trong luồng AI, tạm dừng worker.")
                    break
                time.sleep(0.2)

    worker_thread = threading.Thread(target=_ai_worker, daemon=True)
    worker_thread.start()

    selector = PriorityZoneSelector(grace_frames=5)
    session = IntentAttendanceSession(require_liveness=True)
    liveness = LivenessChallenge(
        timeout_sec=config.LIVENESS_TIMEOUT_SEC,
        mirrored_input=False,
        required_steps=config.LIVENESS_STEPS,
        real_score_threshold=config.ANTISPOOF_THRESHOLD,
    )
    notification = AttendanceNotification(duration_sec=5.0)
    last_processed_seq = 0
    selected_face = None
    liveness_passed = False
    liveness_prompt = None
    grace_holding = False

    try:
        while True:
            ret, raw_frame = cap.read()
            if not ret:
                logger.error("Mất kết nối camera")
                break
            capture_ts = time.time()

            # --- Đẩy ảnh gốc CHƯA LẬT + timestamp chụp cho luồng AI (đồng bộ với lúc đăng ký) ---
            with frame_lock:
                shared_state["pending_frame"] = (raw_frame.copy(), capture_ts)
            new_frame_event.set()

            with result_lock:
                frame_result = shared_state["latest_result"]
                frame_result_ts = shared_state["latest_result_ts"]
                frame_result_seq = shared_state["latest_result_seq"]

            # --- Chỉ lật ngang (mirror) ở bước hiển thị ---
            display_base = cv2.flip(raw_frame, 1)

            # --- Vẽ Priority Zone bán trong suốt (chỉ blend vùng ROI để tối ưu tốc độ) ---
            h_img, w_img = display_base.shape[:2]
            zx1, zy1, zx2, zy2 = get_priority_zone_rect(w_img, h_img)
            m_zx1, m_zx2 = max(0, w_img - zx2), min(w_img, w_img - zx1)
            base_frame = display_base.copy()
            roi = base_frame[zy1:zy2, m_zx1:m_zx2]
            if roi.size > 0:
                green_fill = roi.copy()
                green_fill[:] = (144, 238, 144)
                cv2.addWeighted(green_fill, 0.22, roi, 0.78, 0, roi)
            cv2.rectangle(base_frame, (m_zx1, zy1), (m_zx2, zy2), (0, 160, 0), 2)

            # --- Quy đổi tọa độ từ ảnh AI (chưa lật) sang ảnh hiển thị (đã lật) ---
            if frame_result is not None:
                display_result = mirror_frame_result(frame_result, w_img)
                display = pipeline.draw_results(
                    base_frame, display_result,
                    show_similarity=show_detail,
                    show_fps=False,
                )
                display = draw_best_guess_labels(display, display_result, pipeline)
                if show_aligned:
                    draw_aligned_faces(display, display_result)
            else:
                display = base_frame

            # --- Kiểm tra hết hạn thông báo 5 giây → reset phiên cho người tiếp theo ---
            if notification.clear_if_expired():
                liveness.reset()
                session.set_liveness_passed(None)
                session.cancel()
                selector.reset()
                liveness_passed = False
                liveness_prompt = None
                selected_face = None
                grace_holding = False

            # --- Chỉ cập nhật selection, tracking & liveness khi có kết quả AI mới và không đang hiện thông báo ---
            if frame_result_seq != last_processed_seq and not notification.is_active():
                last_processed_seq = frame_result_seq
                all_results = frame_result.results if frame_result else []
                recognized_ids = [r.employee_id for r in all_results if r.is_recognized and r.employee_id]
                if all_results:
                    logger.debug(
                        f"AI seq={frame_result_seq} | detected={len(all_results)} | recognized={recognized_ids}"
                    )

                t_sel_start = time.perf_counter()
                selected_face, liveness_passed, liveness_prompt, grace_holding = process_recognition_step(
                    selector=selector,
                    session=session,
                    liveness=liveness,
                    all_results=all_results,
                    frame_w=w_img,
                    frame_h=h_img,
                    result_timestamp=frame_result_ts,
                    prev_liveness_passed=liveness_passed,
                    prev_liveness_prompt=liveness_prompt,
                )
                sel_ms = (time.perf_counter() - t_sel_start) * 1000
                det_ms = frame_result.frame_time_ms if frame_result else 0.0
                logger.debug(
                    f"AI seq={frame_result_seq} | det_ms={det_ms:.1f} | select_ms={sel_ms:.2f} "
                    f"| priority_selected={selected_face.employee_id if selected_face else None} "
                    f"| grace_hold={grace_holding} | state={session.state.value}"
                )

                if (
                    selected_face is not None
                    and liveness_passed
                    and attendance_mode in ("check_in", "check_out")
                    and session.state == SessionState.TRACKING
                ):
                    if session.request_intent(attendance_mode):
                        emp_name = session.pending_full_name or selected_face.full_name
                        emp_id = session.pending_employee_id or selected_face.employee_id
                        res = session.confirm(db)
                        logger.debug(
                            f"Immediate confirm after liveness | emp={emp_id} | mode={attendance_mode} "
                            f"| action={res.get('action') if res else None}"
                        )
                        if res:
                            notification.show_result(res, emp_name)
                            if res.get("action") in ("check_in", "check_out") and emp_id:
                                _attendance_overlay[emp_id] = {
                                    "result": res,
                                    "name": emp_name,
                                    "expire": time.time() + 5.0,
                                }

            if selected_face is not None:
                sx1, sy1, sx2, sy2 = [int(v) for v in mirror_bbox_x(selected_face.detected_face.bbox, w_img)]
                cv2.rectangle(display, (sx1, sy1), (sx2, sy2), (0, 255, 255), 3)

            status_line = (
                f"[{session.state.value}] {liveness_prompt}"
                if ((selected_face is not None or grace_holding) and not liveness_passed and liveness_prompt)
                else f"[{session.state.value}] {session.status_message}"
            )

            max_status_w = max(200, w_img - 48)
            status_pad = 10
            if notification.is_active():
                banner_color = (0, 230, 100) if notification.is_success else (0, 120, 255)
                title_size = 30
                tw_title, th_title = measure_text(notification.title, size=title_size)
                while tw_title + status_pad * 2 > max_status_w and title_size > 16:
                    title_size -= 2
                    tw_title, th_title = measure_text(notification.title, size=title_size)

                det_size = 24
                tw_det, _ = measure_text(notification.detail, size=det_size)
                while tw_det + status_pad * 2 > max_status_w and det_size > 14:
                    det_size -= 2
                    tw_det, _ = measure_text(notification.detail, size=det_size)

                put_text_box_vi(
                    display,
                    notification.title,
                    (max(20, (w_img - tw_title - status_pad * 2) // 2), 20),
                    size=title_size,
                    text_color=banner_color,
                    bg_color=(15, 15, 15),
                    padding=status_pad,
                    alpha=0.82,
                )
                put_text_box_vi(
                    display,
                    notification.detail,
                    (max(20, (w_img - tw_det - status_pad * 2) // 2), 20 + th_title + status_pad * 2 + 6),
                    size=det_size,
                    text_color=(245, 245, 245),
                    bg_color=(15, 15, 15),
                    padding=8,
                    alpha=0.82,
                )
            else:
                guide_color = (
                    (0, 255, 255) if session.state == SessionState.PENDING_CONFIRM
                    else (0, 220, 255) if ((selected_face is not None or grace_holding) and not liveness_passed)
                    else (0, 255, 120) if session.state == SessionState.TRACKING
                    else (200, 200, 200)
                )
                status_size = 30
                tw_status, _ = measure_text(status_line, size=status_size)
                while tw_status + status_pad * 2 > max_status_w and status_size > 16:
                    status_size -= 2
                    tw_status, _ = measure_text(status_line, size=status_size)
                status_x = max(20, (w_img - tw_status - status_pad * 2) // 2)
                put_text_box_vi(
                    display,
                    status_line,
                    (status_x, 20),
                    size=status_size,
                    text_color=guide_color,
                    bg_color=(15, 15, 15),
                    padding=status_pad,
                    alpha=0.82,
                )

            # --- Vẽ overlay chấm công & thống kê ---
            draw_attendance_overlay(display)
            draw_stats_overlay(display, stats, show_detail)

            cv2.imshow(window_name, display)

            # --- Xử lý phím ---
            key = cv2.waitKey(1) & 0xFF

            if key in [ord("q"), ord("Q")]:
                break
            elif key == 27:  # ESC
                if session.state == SessionState.PENDING_CONFIRM:
                    session.cancel()
                    liveness.reset()
                    session.set_liveness_passed(None)
                    liveness_passed = False
                else:
                    break
            elif key in [ord("1"), ord("i"), ord("I")]:
                if liveness_passed:
                    session.request_intent("check_in")
            elif key in [ord("2"), ord("o"), ord("O")]:
                if liveness_passed:
                    session.request_intent("check_out")
            elif key in [ord("y"), ord("Y"), 13]:  # Y hoặc Enter
                emp_name = session.pending_full_name or (selected_face.full_name if selected_face else "")
                emp_id = session.pending_employee_id or (selected_face.employee_id if selected_face else "")
                res = session.confirm(db)
                logger.debug(f"Confirm key pressed | result_action={res.get('action') if res else None}")
                if res:
                    notification.show_result(res, emp_name)
                    if res.get("action") in ("check_in", "check_out") and emp_id:
                        _attendance_overlay[emp_id] = {
                            "result": res,
                            "name": emp_name,
                            "expire": time.time() + 3.0,
                        }
            elif key in [ord("n"), ord("N")]:
                if session.state == SessionState.PENDING_CONFIRM:
                    session.cancel()
                    liveness.reset()
                    session.set_liveness_passed(None)
                    liveness_passed = False

            elif key in [ord("s"), ord("S")]:    # Screenshot
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = screenshot_dir / f"screenshot_{ts}.jpg"
                cv2.imwrite(str(path), display)
                logger.info(f"Đã lưu screenshot: {path}")

            elif key in [ord("a"), ord("A")]:    # Toggle aligned faces
                show_aligned = not show_aligned
                logger.info(f"Aligned faces: {'ON' if show_aligned else 'OFF'}")

            elif key in [ord("r"), ord("R")]:    # Reset stats
                stats.reset()
                logger.info("Đã reset thống kê")

            elif key in [ord("t"), ord("T")]:    # Xem chấm công hôm nay
                db.print_today()
    finally:
        stop_event.set()
        new_frame_event.set()
        worker_thread.join(timeout=2.0)
        cap.release()
        cv2.destroyAllWindows()

    # In thống kê cuối
    summary = stats.summary()
    logger.info("=" * 45)
    logger.info("KẾT QUẢ PHIÊN NHẬN DIỆN")
    logger.info("=" * 45)
    for k, v in summary.items():
        logger.info(f"  {k:<20}: {v}")
    logger.info("=" * 45)


# ------------------------------------------------------------------
# Chế độ 2: Ảnh tĩnh
# ------------------------------------------------------------------

def run_image(pipeline: FaceRecognitionPipeline, image_path: str) -> None:
    """Nhận diện từ file ảnh tĩnh, hiển thị kết quả."""
    import cv2

    frame = FaceDetector.preprocess_image(image_path)
    if frame is None:
        logger.error(f"Không đọc được ảnh: {image_path}")
        sys.exit(1)

    logger.info(f"Xử lý ảnh: {image_path}")

    frame_result = pipeline.process_frame(frame)
    display = pipeline.draw_results(frame, frame_result, show_similarity=True)

    # In kết quả ra console
    logger.info(f"Phát hiện {frame_result.face_count} khuôn mặt:")
    for i, res in enumerate(frame_result.results):
        if res.is_recognized:
            logger.success(
                f"  [{i+1}] {res.full_name} ({res.employee_id}) | "
                f"similarity={res.similarity:.3f} | "
                f"{res.processing_time_ms:.1f}ms"
            )
        else:
            logger.warning(
                f"  [{i+1}] {res.status.value} | "
                f"{res.processing_time_ms:.1f}ms"
            )

    # Hiển thị ảnh
    window_name = f"Result: {Path(image_path).name}"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, display)
    logger.info("Nhấn phím bất kỳ để thoát...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Lưu ảnh kết quả
    out_path = Path(image_path).stem + "_result.jpg"
    cv2.imwrite(out_path, display)
    logger.info(f"Đã lưu kết quả: {out_path}")


# ------------------------------------------------------------------
# Chế độ 3: Benchmark
# ------------------------------------------------------------------

def run_benchmark(
    pipeline: FaceRecognitionPipeline,
    folder_path: str,
) -> None:
    """
    Đo hiệu năng trên tập ảnh test.

    Cấu trúc thư mục benchmark:
      data/test_images/
      ├── EMP001_Nguyen_Van_A_01.jpg   ← tên file: <id>_..._<số>.jpg
      ├── EMP001_Nguyen_Van_A_02.jpg
      ├── EMP002_Tran_Thi_B_01.jpg
      └── unknown_person_01.jpg        ← bắt đầu bằng 'unknown' → không có trong DB
    """
    folder = Path(folder_path)
    if not folder.exists():
        logger.error(f"Thư mục không tồn tại: {folder_path}")
        sys.exit(1)

    image_files = list(folder.glob("*.jpg")) + \
                  list(folder.glob("*.jpeg")) + \
                  list(folder.glob("*.png"))

    if not image_files:
        logger.error(f"Không tìm thấy ảnh trong: {folder_path}")
        sys.exit(1)

    logger.info(f"Benchmark trên {len(image_files)} ảnh...")

    latencies   = []
    recognized  = 0
    unknown     = 0
    no_face     = 0

    correct     = 0   # nhận đúng người (nếu có ground truth từ tên file)
    incorrect   = 0   # nhận sai người
    total_gt    = 0   # tổng ảnh có ground truth

    from tqdm import tqdm

    for img_path in tqdm(sorted(image_files), desc="Benchmark"):
        frame = FaceDetector.preprocess_image(str(img_path))
        if frame is None:
            continue

        t0 = time.time()
        frame_result = pipeline.process_frame(frame)
        latency_ms = (time.time() - t0) * 1000
        latencies.append(latency_ms)

        if frame_result.face_count == 0:
            no_face += 1
            continue

        res = frame_result.results[0]  # lấy khuôn mặt lớn nhất

        if res.is_recognized:
            recognized += 1
        else:
            unknown += 1

        # Kiểm tra ground truth từ tên file
        # Quy ước: tên file bắt đầu bằng employee_id (vd: EMP001_...)
        stem = img_path.stem
        parts = stem.split("_")
        gt_id = parts[0] if parts else None

        if gt_id and gt_id.upper() != "UNKNOWN":
            total_gt += 1
            if res.is_recognized and res.employee_id == gt_id:
                correct += 1
            elif res.is_recognized and res.employee_id != gt_id:
                incorrect += 1

    # --- In kết quả ---
    total = len(image_files) - no_face
    accuracy = correct / total_gt * 100 if total_gt > 0 else 0.0
    avg_lat  = float(np.mean(latencies)) if latencies else 0.0
    p50      = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95      = float(np.percentile(latencies, 95)) if latencies else 0.0

    logger.info("")
    logger.info("=" * 50)
    logger.info("KẾT QUẢ BENCHMARK")
    logger.info("=" * 50)
    logger.info(f"  Tổng ảnh           : {len(image_files)}")
    logger.info(f"  Không có khuôn mặt : {no_face}")
    logger.info(f"  Nhận diện thành công: {recognized}")
    logger.info(f"  Không xác định     : {unknown}")
    logger.info(f"  Ảnh có ground truth: {total_gt}")
    logger.info(f"  Nhận đúng người    : {correct}")
    logger.info(f"  Nhận sai người     : {incorrect}")
    logger.info(f"  Accuracy (GT)      : {accuracy:.1f}%")
    logger.info(f"  Latency avg        : {avg_lat:.1f}ms")
    logger.info(f"  Latency p50        : {p50:.1f}ms")
    logger.info(f"  Latency p95        : {p95:.1f}ms")
    logger.info(f"  FPS tương đương    : {1000/avg_lat:.1f}" if avg_lat > 0 else "  FPS: N/A")
    logger.info(f"  Threshold          : {config.SIMILARITY_THRESHOLD}")
    logger.info("=" * 50)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Test nhận diện khuôn mặt real-time",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--image",
        type=str,
        help="Đường dẫn ảnh tĩnh để nhận diện",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Chạy benchmark trên thư mục ảnh",
    )
    parser.add_argument(
        "--folder",
        type=str,
        default=str(Path(config.DATA_DIR) / "test_images"),
        help="Thư mục ảnh cho benchmark (mặc định: data/test_images)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        help="Override similarity threshold (mặc định từ .env)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["auto", "check_in", "check_out"],
        default="auto",
        help="Chế độ chấm công (auto, check_in, check_out)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Override threshold nếu được cung cấp qua CLI
    if args.threshold is not None:
        config.SIMILARITY_THRESHOLD = args.threshold
        logger.info(f"Override threshold: {config.SIMILARITY_THRESHOLD}")

    # Khởi tạo pipeline
    pipeline = FaceRecognitionPipeline()
    try:
        pipeline.initialize()

        # Thông tin hệ thống trước khi chạy
        stats = pipeline.get_stats()
        logger.info(
            f"Hệ thống: {stats['total_employees']} nhân viên | "
            f"{stats['total_vectors']} vectors | "
            f"threshold={config.SIMILARITY_THRESHOLD}"
        )

        if stats["total_employees"] == 0:
            logger.warning(
                "Chưa có nhân viên nào trong database! "
                "Hãy chạy register_employee.py trước."
            )

        # Chọn chế độ chạy
        if args.benchmark:
            run_benchmark(pipeline, args.folder)
        elif args.image:
            run_image(pipeline, args.image)
        else:
            run_camera(pipeline, attendance_mode=args.mode)
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
