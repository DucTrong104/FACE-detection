"""
Script trực quan hóa pipeline vector real-time.

Hiển thị đồng thời:
  - Camera feed với bounding box khuôn mặt
  - Panel similarity bar chart cho từng khuôn mặt phát hiện được
  - Heatmap vector 512 chiều
  - Phán quyết: NHAN DIEN DUOC / NGUOI MOI

Phím tắt:
  Q / ESC  : thoát
  S        : lưu screenshot
  F        : freeze frame (dừng để quan sát)
  +/-      : tăng/giảm ngưỡng 0.05
  R        : reset ngưỡng về mặc định

Cách dùng:
  python scripts/visualize_pipeline.py
  python scripts/visualize_pipeline.py --threshold 0.45
"""

import sys
import os
import argparse
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
from loguru import logger

from core.pipeline import FaceRecognitionPipeline, RecognitionStatus
from core.vector_store import VectorStoreUnavailableError
from core.vector_visualizer import VectorVisualizer, VectorPanelData
from core.config import config


# ------------------------------------------------------------------
# Logger
# ------------------------------------------------------------------
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
    level="INFO",
)


# ------------------------------------------------------------------
# Hàm thu thập dữ liệu panel cho tất cả khuôn mặt trong frame
# ------------------------------------------------------------------

def collect_panel_data(pipeline: FaceRecognitionPipeline, frame: np.ndarray):
    """
    Chạy pipeline đầy đủ và thu thập dữ liệu để vẽ panel.

    Khác với process_frame() thông thường, hàm này query Qdrant
    KHÔNG dùng score_threshold để lấy tất cả candidates —
    kể cả những người dưới ngưỡng — phục vụ hiển thị bar chart đầy đủ.

    Returns:
        frame_result : kết quả nhận diện chuẩn
        panels       : danh sách VectorPanelData cho mỗi khuôn mặt
    """
    frame_result = pipeline.process_frame(frame)
    panels = []

    for i, res in enumerate(frame_result.results):
        if res.embedding is None:
            continue

        # Lấy TẤT CẢ candidates không lọc threshold để hiển thị đầy đủ
        try:
            all_candidates = pipeline.store.search(
                res.embedding,
                top_k=config.TOP_K,
                score_threshold=0.0,    # không lọc
            )
        except VectorStoreUnavailableError:
            all_candidates = []

        panels.append(VectorPanelData(
            embedding=res.embedding,
            all_candidates=all_candidates,
            best_match=res.match,   # None nếu không vượt ngưỡng
            face_index=i,
        ))

    return frame_result, panels


# ------------------------------------------------------------------
# Vẽ thông tin ngưỡng hiện tại lên góc trên trái
# ------------------------------------------------------------------

def draw_threshold_info(frame: np.ndarray, threshold: float, default: float) -> np.ndarray:
    font   = cv2.FONT_HERSHEY_SIMPLEX
    h, w   = frame.shape[:2]
    color  = (0, 255, 160) if threshold == default else (0, 215, 255)

    lines = [
        f"Nguong: {threshold:.2f}  (+/- de dieu chinh)",
        f"[F] Freeze  [S] Screenshot  [Q] Thoat",
    ]
    for i, line in enumerate(lines):
        cv2.putText(
            frame, line,
            (10, 22 + i * 18),
            font, 0.46,
            color, 1, cv2.LINE_AA,
        )
    return frame


# ------------------------------------------------------------------
# Vẽ bounding box + trạng thái lên frame
# ------------------------------------------------------------------

def draw_face_boxes(frame: np.ndarray, frame_result, panels) -> np.ndarray:
    """Vẽ bbox và nhãn trạng thái cho từng khuôn mặt."""
    font = cv2.FONT_HERSHEY_SIMPLEX

    for i, res in enumerate(frame_result.results):
        x1, y1, x2, y2 = res.detected_face.bbox

        # Màu viền theo kết quả
        if res.status == RecognitionStatus.RECOGNIZED:
            color = (0, 220, 80)
            label = f"{res.full_name}  {res.similarity:.2f}"
        elif res.status == RecognitionStatus.UNKNOWN:
            color = (0, 60, 220)
            label = "NGUOI MOI"
        elif res.status == RecognitionStatus.AMBIGUOUS:
            color = (0, 215, 255)
            label = "KHONG RO"
        elif res.status == RecognitionStatus.LOW_QUALITY:
            color = (80, 80, 80)
            label = "CHAT LUONG THAP"
        else:
            color = (60, 60, 60)
            label = "LOI"

        # Bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Nhãn trên bbox
        (tw, th), _ = cv2.getTextSize(label, font, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)
        cv2.putText(
            frame, label,
            (x1 + 4, y1 - 5),
            font, 0.55, (0, 0, 0), 1, cv2.LINE_AA,
        )

        # Số thứ tự khuôn mặt (khớp với panel bên phải)
        cv2.putText(
            frame, f"#{i+1}",
            (x1 + 4, y2 - 5),
            font, 0.5, color, 1, cv2.LINE_AA,
        )

    return frame


# ------------------------------------------------------------------
# Main camera loop
# ------------------------------------------------------------------

def run_visualize(threshold_override: float = None, pipeline: FaceRecognitionPipeline = None):
    # Khởi tạo pipeline (chỉ đóng trong finally nếu do run_visualize tự tạo)
    owned_pipeline = pipeline is None
    if pipeline is None:
        pipeline = FaceRecognitionPipeline()
    should_close = owned_pipeline and not getattr(pipeline, "_initialized", False)
    cap = None

    try:
        pipeline.initialize()

        # Kiểm tra có nhân viên nào chưa
        stats = pipeline.get_stats()
        if stats["total_employees"] == 0:
            logger.warning("Chưa có nhân viên nào trong database!")
            logger.warning("Chạy: python start.py --register  để đăng ký trước.")
            logger.warning("Vẫn tiếp tục — khuôn mặt sẽ hiển thị là NGUOI MOI.")

        # Khởi tạo visualizer
        visualizer = VectorVisualizer()
        if threshold_override is not None:
            visualizer.threshold = threshold_override
            config.SIMILARITY_THRESHOLD = threshold_override

        default_threshold = visualizer.threshold

        # Mở camera
        cap = cv2.VideoCapture(config.CAMERA_SOURCE)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            logger.error(f"Không mở được camera: {config.CAMERA_SOURCE}")
            sys.exit(1)

        logger.info(
            f"Visualizer sẵn sàng | "
            f"threshold={visualizer.threshold:.2f} | "
            f"{stats['total_employees']} nhân viên"
        )
        logger.info("Phím: Q=thoát  S=screenshot  F=freeze  +/-=ngưỡng  R=reset")

        screenshot_dir = Path(config.LOGS_DIR) / "screenshots"
        screenshot_dir.mkdir(parents=True, exist_ok=True)

        frozen       = False
        frozen_frame = None
        last_panels  = []
        last_result  = None

        window_name = "Vector Pipeline Visualizer"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)

        while True:
            if not frozen:
                ret, raw_frame = cap.read()
                if not ret:
                    logger.error("Mất kết nối camera")
                    break

                # Lật ngang (mirror)
                raw_frame = cv2.flip(raw_frame, 1)

                # Tăng sáng
                frame = cv2.convertScaleAbs(raw_frame, alpha=1.3, beta=30)

                # Thu thập dữ liệu
                frame_result, panels = collect_panel_data(pipeline, frame)
                last_panels = panels
                last_result = frame_result
            else:
                # Freeze: dùng frame và panels cuối cùng
                frame       = frozen_frame.copy()
                panels      = last_panels
                frame_result = last_result

            # --- Vẽ lên display ---
            display = frame.copy()

            # 1. Bounding box + nhãn
            if frame_result:
                draw_face_boxes(display, frame_result, panels)

            # 2. Panel vector cho từng khuôn mặt
            if panels:
                # Tính vị trí panel: xếp dọc từ trên xuống bên phải
                h, w    = display.shape[:2]
                panel_w = visualizer.PANEL_W
                gap     = 6

                for i, pd in enumerate(panels):
                    n_rows  = min(len(pd.all_candidates), visualizer.MAX_ROWS)
                    panel_h = visualizer._calc_panel_height(n_rows)
                    py      = 50 + i * (panel_h + gap)

                    if py + panel_h > h:
                        break

                    px = w - panel_w - 8
                    visualizer.draw_panel(display, pd, position=(px, py))

            # 3. Thông tin ngưỡng góc trên trái
            draw_threshold_info(display, visualizer.threshold, default_threshold)

            # 4. Chỉ báo freeze
            if frozen:
                cv2.putText(
                    display, "[ FREEZE ]",
                    (display.shape[1] // 2 - 50, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 215, 255), 2, cv2.LINE_AA,
                )

            # Thời gian xử lý
            if frame_result and frame_result.frame_time_ms > 0:
                fps = 1000 / frame_result.frame_time_ms
                cv2.putText(
                    display, f"FPS: {fps:.1f}",
                    (10, display.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (100, 100, 100), 1, cv2.LINE_AA,
                )

            cv2.imshow(window_name, display)

            # --- Xử lý phím ---
            key = cv2.waitKey(1) & 0xFF

            if key in [ord("q"), ord("Q"), 27]:
                break

            elif key in [ord("s"), ord("S")]:
                ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = screenshot_dir / f"viz_{ts}.jpg"
                cv2.imwrite(str(path), display)
                logger.info(f"Screenshot: {path}")

            elif key in [ord("f"), ord("F")]:
                frozen = not frozen
                if frozen:
                    frozen_frame = frame.copy()
                    logger.info("FREEZE ON — nhấn F để tiếp tục")
                else:
                    logger.info("FREEZE OFF")

            elif key == ord("+") or key == ord("="):
                visualizer.threshold = round(
                    min(visualizer.threshold + 0.05, 0.95), 2
                )
                config.SIMILARITY_THRESHOLD = visualizer.threshold
                pipeline.store.search.__func__  # không cần làm gì, threshold đọc từ config
                logger.info(f"Ngưỡng tăng → {visualizer.threshold:.2f}")

            elif key == ord("-"):
                visualizer.threshold = round(
                    max(visualizer.threshold - 0.05, 0.10), 2
                )
                config.SIMILARITY_THRESHOLD = visualizer.threshold
                logger.info(f"Ngưỡng giảm → {visualizer.threshold:.2f}")

            elif key in [ord("r"), ord("R")]:
                visualizer.threshold        = default_threshold
                config.SIMILARITY_THRESHOLD = default_threshold
                logger.info(f"Reset ngưỡng → {default_threshold:.2f}")

            # Lưu frame hiện tại để freeze nếu cần
            if not frozen:
                frozen_frame = frame.copy()

    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        if should_close:
            pipeline.close()
        logger.info("Đã thoát visualizer.")


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Trực quan hóa pipeline vector ArcFace + Qdrant"
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help=f"Override ngưỡng similarity (mặc định: {config.SIMILARITY_THRESHOLD})",
    )
    args = parser.parse_args()
    run_visualize(threshold_override=args.threshold)


if __name__ == "__main__":
    main()
