"""
Module trực quan hóa pipeline vector — Tùy chọn A.

Hiển thị trên màn hình camera:
  1. Panel similarity bar chart: so sánh vector khuôn mặt với tất cả người trong DB
  2. Vector preview: 512 chiều rút gọn thành heatmap 32x16
  3. Kết quả phán quyết: vượt ngưỡng → nhận diện được, không → người mới

Ví dụ panel:
  ┌──────────────────────────────────────────┐
  │  VECTOR SIMILARITY                       │
  │  Query vector: [0.12, -0.34, 0.07, ...]  │
  │                                          │
  │  Nguyen Van A  ████████████████░░  0.73 ✓│
  │  Tran Thi B    ████████░░░░░░░░░░  0.41  │
  │  Le Van C      █████░░░░░░░░░░░░░  0.28  │
  │  ─────── Ngưỡng: 0.50 ───────────────    │
  │                                          │
  │  → NHẬN DIỆN: Nguyen Van A               │
  │    Độ tin cậy: 73%                       │
  └──────────────────────────────────────────┘
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass

from core.config import config
from core.vector_store import SearchResult


# ------------------------------------------------------------------
# Màu sắc
# ------------------------------------------------------------------
class Colors:
    PANEL_BG        = (20, 20, 20)       # nền panel tối
    PANEL_BORDER    = (60, 60, 60)       # viền panel
    TEXT_WHITE      = (230, 230, 230)    # text chính
    TEXT_DIM        = (130, 130, 130)    # text phụ
    TEXT_YELLOW     = (0, 215, 255)      # nhãn gần đúng
    BAR_MATCH       = (50, 205, 50)      # xanh lá — vượt ngưỡng
    BAR_CLOSE       = (0, 165, 255)      # cam — gần ngưỡng (80–99%)
    BAR_LOW         = (80, 80, 180)      # xanh tím — dưới ngưỡng
    BAR_BG          = (45, 45, 45)       # nền thanh bar
    THRESHOLD_LINE  = (0, 100, 255)      # đỏ cam — đường ngưỡng
    RESULT_OK       = (0, 220, 80)       # xanh — kết quả nhận diện OK
    RESULT_NEW      = (0, 80, 220)       # đỏ — người mới
    VECTOR_POS      = (0, 180, 80)       # xanh — chiều dương
    VECTOR_NEG      = (0, 60, 200)       # đỏ — chiều âm
    VECTOR_ZERO     = (40, 40, 40)       # xám — gần 0


@dataclass
class VectorPanelData:
    """Dữ liệu cần thiết để vẽ panel cho một khuôn mặt."""
    embedding: np.ndarray            # vector 512 chiều
    all_candidates: List[SearchResult]  # tất cả kết quả từ Qdrant (không lọc threshold)
    best_match: Optional[SearchResult]  # kết quả tốt nhất vượt ngưỡng (None = người mới)
    face_index: int = 0              # thứ tự khuôn mặt trong frame


class VectorVisualizer:
    """
    Vẽ panel trực quan hóa pipeline vector lên frame camera.

    Luồng hiển thị:
      Khuôn mặt được phát hiện
        → ArcFace trích xuất vector 512 chiều
        → Qdrant tìm top-k nearest neighbor
        → Hiển thị similarity từng người dạng bar chart
        → Vẽ đường ngưỡng
        → Phán quyết: nhận diện / người mới
    """

    FONT       = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SMALL = 0.42
    FONT_MED   = 0.52
    FONT_LARGE = 0.65

    # Kích thước panel
    PANEL_W    = 320
    PANEL_PAD  = 10       # padding bên trong panel
    BAR_H      = 16       # chiều cao mỗi thanh bar
    BAR_GAP    = 6        # khoảng cách giữa các bar
    MAX_ROWS   = 6        # hiện tối đa 6 người

    # Kích thước vector heatmap
    HEATMAP_W  = 128
    HEATMAP_H  = 24

    def __init__(self):
        self.threshold = config.SIMILARITY_THRESHOLD

    # ------------------------------------------------------------------
    # API chính
    # ------------------------------------------------------------------

    def draw_panel(
        self,
        frame: np.ndarray,
        panel_data: VectorPanelData,
        position: str = "right",   # "right" | "left" | (x, y)
    ) -> np.ndarray:
        """
        Vẽ panel trực quan hóa lên frame.

        Args:
            frame: Frame camera BGR.
            panel_data: Dữ liệu vector và candidates.
            position: Vị trí panel ("right", "left", hoặc tuple (x, y)).

        Returns:
            Frame đã vẽ panel.
        """
        h, w = frame.shape[:2]

        # Tính chiều cao panel dựa trên số candidates
        n_rows   = min(len(panel_data.all_candidates), self.MAX_ROWS)
        panel_h  = self._calc_panel_height(n_rows)

        # Xác định vị trí panel
        if position == "right":
            px = w - self.PANEL_W - 8
            py = 8
        elif position == "left":
            px = 8
            py = 8
        else:
            px, py = position

        # Clamp trong frame
        px = max(0, min(px, w - self.PANEL_W))
        py = max(0, min(py, h - panel_h))

        # Vẽ nền panel bán trong suốt
        self._draw_panel_bg(frame, px, py, self.PANEL_W, panel_h)

        # Vẽ nội dung bên trong
        cursor_y = py + self.PANEL_PAD
        cursor_y = self._draw_header(frame, px, cursor_y, panel_data)
        cursor_y = self._draw_vector_heatmap(frame, px, cursor_y, panel_data.embedding)
        cursor_y = self._draw_separator(frame, px, cursor_y)
        cursor_y = self._draw_bars(frame, px, cursor_y, panel_data)
        cursor_y = self._draw_separator(frame, px, cursor_y)
        cursor_y = self._draw_verdict(frame, px, cursor_y, panel_data)

        return frame

    def draw_all_panels(
        self,
        frame: np.ndarray,
        panels: List[VectorPanelData],
    ) -> np.ndarray:
        """Vẽ panel cho nhiều khuôn mặt cùng lúc (xếp dọc bên phải)."""
        h, w    = frame.shape[:2]
        n_rows  = min(self.MAX_ROWS, 6)
        panel_h = self._calc_panel_height(n_rows)
        gap     = 6

        for i, pd in enumerate(panels):
            py = 8 + i * (panel_h + gap)
            if py + panel_h > h:
                break
            px = w - self.PANEL_W - 8
            self.draw_panel(frame, pd, position=(px, py))

        return frame

    # ------------------------------------------------------------------
    # Vẽ từng phần của panel
    # ------------------------------------------------------------------

    def _draw_panel_bg(
        self,
        frame: np.ndarray,
        x: int, y: int, w: int, h: int,
        alpha: float = 0.82,
    ) -> None:
        """Nền panel bán trong suốt."""
        x2, y2 = min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
        roi = frame[y:y2, x:x2]
        bg  = np.full_like(roi, Colors.PANEL_BG)
        cv2.addWeighted(bg, alpha, roi, 1 - alpha, 0, roi)
        frame[y:y2, x:x2] = roi
        # Viền
        cv2.rectangle(frame, (x, y), (x2 - 1, y2 - 1), Colors.PANEL_BORDER, 1)

    def _draw_header(
        self,
        frame: np.ndarray,
        x: int, y: int,
        pd: VectorPanelData,
    ) -> int:
        """Tiêu đề panel + thông tin vector."""
        p = self.PANEL_PAD

        # Tiêu đề
        cv2.putText(
            frame, "VECTOR SIMILARITY",
            (x + p, y + 12),
            self.FONT, self.FONT_MED,
            Colors.TEXT_WHITE, 1, cv2.LINE_AA,
        )
        y += 18

        # Số chiều + norm
        norm = float(np.linalg.norm(pd.embedding))
        dim  = len(pd.embedding)
        info = f"dim={dim}  ||v||={norm:.3f}  face#{pd.face_index + 1}"
        cv2.putText(
            frame, info,
            (x + p, y + 10),
            self.FONT, self.FONT_SMALL,
            Colors.TEXT_DIM, 1, cv2.LINE_AA,
        )
        y += 14

        # Preview 8 giá trị đầu của vector
        preview_vals = pd.embedding[:8]
        preview_str  = "v: [" + "  ".join(f"{v:+.2f}" for v in preview_vals) + " ...]"
        cv2.putText(
            frame, preview_str,
            (x + p, y + 10),
            self.FONT, 0.35,
            Colors.TEXT_DIM, 1, cv2.LINE_AA,
        )
        y += 14

        return y

    def _draw_vector_heatmap(
        self,
        frame: np.ndarray,
        x: int, y: int,
        embedding: np.ndarray,
    ) -> int:
        """
        Vẽ heatmap mini của vector 512 chiều.
        Mỗi pixel = 1 chiều của vector.
        Xanh = dương, Đỏ = âm, Tối = gần 0.
        """
        p = self.PANEL_PAD
        hw, hh = self.HEATMAP_W, self.HEATMAP_H

        # Rút gọn 512 → 128 bằng cách lấy trung bình từng nhóm 4
        n = len(embedding)
        step = n // hw
        compressed = np.array([
            embedding[i * step:(i + 1) * step].mean()
            for i in range(hw)
        ])

        # Normalize về [-1, 1]
        max_abs = max(abs(compressed).max(), 1e-6)
        normalized = compressed / max_abs

        # Vẽ từng cột
        for i, val in enumerate(normalized):
            cx = x + p + i
            if cx >= frame.shape[1]:
                break

            # Màu theo giá trị
            if val > 0.1:
                intensity = int(val * 200)
                color = (0, intensity + 55, 0)         # xanh lá
            elif val < -0.1:
                intensity = int(abs(val) * 200)
                color = (0, 0, intensity + 55)          # đỏ
            else:
                color = Colors.VECTOR_ZERO

            cv2.line(
                frame,
                (cx, y),
                (cx, y + hh),
                color, 1,
            )

        # Label
        cv2.putText(
            frame, "vector heatmap (xanh=+  do=-)",
            (x + p, y + hh + 10),
            self.FONT, 0.35,
            Colors.TEXT_DIM, 1, cv2.LINE_AA,
        )

        return y + hh + 14

    def _draw_separator(self, frame: np.ndarray, x: int, y: int) -> int:
        """Vẽ đường kẻ ngang phân cách."""
        x2 = x + self.PANEL_W - self.PANEL_PAD
        cv2.line(frame, (x + self.PANEL_PAD, y + 3), (x2, y + 3),
                 Colors.PANEL_BORDER, 1)
        return y + 8

    def _draw_bars(
        self,
        frame: np.ndarray,
        x: int, y: int,
        pd: VectorPanelData,
    ) -> int:
        """
        Vẽ similarity bar chart cho tất cả candidates.
        Đường ngưỡng màu đỏ cam cắt ngang tất cả các bar.
        """
        p        = self.PANEL_PAD
        bar_x    = x + p
        bar_w    = self.PANEL_W - p * 2 - 50   # 50px dành cho text similarity
        label_x  = bar_x + bar_w + 4

        candidates = pd.all_candidates[:self.MAX_ROWS]

        if not candidates:
            cv2.putText(
                frame, "  (Chua co du lieu trong DB)",
                (x + p, y + 14),
                self.FONT, self.FONT_SMALL,
                Colors.TEXT_DIM, 1, cv2.LINE_AA,
            )
            return y + 20

        # Tính vị trí đường ngưỡng (pixel)
        threshold_px = bar_x + int(self.threshold * bar_w)

        for i, cand in enumerate(candidates):
            row_y     = y + i * (self.BAR_H + self.BAR_GAP)
            sim       = cand.similarity
            fill_w    = int(sim * bar_w)
            fill_w    = max(fill_w, 2)

            # Màu bar theo mức similarity
            if sim >= self.threshold:
                bar_color = Colors.BAR_MATCH
            elif sim >= self.threshold * 0.8:
                bar_color = Colors.BAR_CLOSE
            else:
                bar_color = Colors.BAR_LOW

            # Nền bar
            cv2.rectangle(
                frame,
                (bar_x, row_y),
                (bar_x + bar_w, row_y + self.BAR_H),
                Colors.BAR_BG, -1,
            )

            # Fill bar
            cv2.rectangle(
                frame,
                (bar_x, row_y),
                (bar_x + fill_w, row_y + self.BAR_H),
                bar_color, -1,
            )

            # Tên nhân viên (rút gọn nếu dài)
            name = cand.full_name
            if len(name) > 14:
                name = name[:13] + "."
            name_color = Colors.TEXT_WHITE if sim >= self.threshold else Colors.TEXT_DIM
            cv2.putText(
                frame, name,
                (bar_x + 3, row_y + self.BAR_H - 3),
                self.FONT, 0.38,
                name_color, 1, cv2.LINE_AA,
            )

            # Giá trị similarity bên phải
            sim_str = f"{sim:.2f}"
            check   = " v" if sim >= self.threshold else ""
            cv2.putText(
                frame, sim_str + check,
                (label_x, row_y + self.BAR_H - 3),
                self.FONT, 0.40,
                bar_color, 1, cv2.LINE_AA,
            )

        total_bar_h = len(candidates) * (self.BAR_H + self.BAR_GAP)

        # Đường ngưỡng dọc cắt qua tất cả bars
        cv2.line(
            frame,
            (threshold_px, y - 2),
            (threshold_px, y + total_bar_h),
            Colors.THRESHOLD_LINE, 2,
        )

        # Label ngưỡng
        cv2.putText(
            frame, f"ng.={self.threshold:.2f}",
            (threshold_px - 10, y + total_bar_h + 10),
            self.FONT, 0.36,
            Colors.THRESHOLD_LINE, 1, cv2.LINE_AA,
        )

        return y + total_bar_h + 16

    def _draw_verdict(
        self,
        frame: np.ndarray,
        x: int, y: int,
        pd: VectorPanelData,
    ) -> int:
        """
        Vẽ phán quyết cuối cùng:
          - Nhận diện được  → tên + % tin cậy, màu xanh
          - Người mới       → thông báo màu đỏ
        """
        p = self.PANEL_PAD

        if pd.best_match is not None:
            # Nhận diện thành công
            confidence = int(pd.best_match.similarity / self.threshold * 100)
            confidence = min(confidence, 100)

            cv2.putText(
                frame, ">> NHAN DIEN DUOC",
                (x + p, y + 13),
                self.FONT, self.FONT_MED,
                Colors.RESULT_OK, 1, cv2.LINE_AA,
            )
            y += 16

            name = pd.best_match.full_name
            cv2.putText(
                frame, f"   {name}",
                (x + p, y + 13),
                self.FONT, self.FONT_MED,
                Colors.TEXT_WHITE, 1, cv2.LINE_AA,
            )
            y += 16

            # Thanh tin cậy
            conf_bar_w = self.PANEL_W - p * 2
            conf_fill  = int(confidence / 100 * conf_bar_w)
            cv2.rectangle(
                frame,
                (x + p, y),
                (x + p + conf_bar_w, y + 10),
                Colors.BAR_BG, -1,
            )
            cv2.rectangle(
                frame,
                (x + p, y),
                (x + p + conf_fill, y + 10),
                Colors.RESULT_OK, -1,
            )
            cv2.putText(
                frame, f"Do tin cay: {confidence}%",
                (x + p, y + 22),
                self.FONT, self.FONT_SMALL,
                Colors.RESULT_OK, 1, cv2.LINE_AA,
            )
            y += 28

        else:
            # Người mới — không tìm thấy ngưỡng
            cv2.putText(
                frame, ">> NGUOI MOI",
                (x + p, y + 13),
                self.FONT, self.FONT_MED,
                Colors.RESULT_NEW, 1, cv2.LINE_AA,
            )
            y += 16

            cv2.putText(
                frame, "   Khong tim duoc nguong",
                (x + p, y + 13),
                self.FONT, self.FONT_SMALL,
                Colors.TEXT_DIM, 1, cv2.LINE_AA,
            )
            y += 16

            # Nếu có candidate gần nhất, hiển thị gợi ý
            if pd.all_candidates:
                best = pd.all_candidates[0]
                gap  = self.threshold - best.similarity
                cv2.putText(
                    frame, f"   Gan nhat: {best.full_name[:12]} ({best.similarity:.2f})",
                    (x + p, y + 13),
                    self.FONT, 0.38,
                    Colors.TEXT_YELLOW, 1, cv2.LINE_AA,
                )
                y += 14
                cv2.putText(
                    frame, f"   Can them {gap:.2f} de dat nguong",
                    (x + p, y + 13),
                    self.FONT, 0.36,
                    Colors.TEXT_DIM, 1, cv2.LINE_AA,
                )
                y += 14

        return y + self.PANEL_PAD

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    def _calc_panel_height(self, n_rows: int) -> int:
        """Tính chiều cao panel dựa trên số hàng."""
        header_h   = 18 + 14 + 14          # 3 dòng header
        heatmap_h  = self.HEATMAP_H + 14   # heatmap + label
        sep_h      = 8 * 2                 # 2 separator
        bars_h     = n_rows * (self.BAR_H + self.BAR_GAP) + 16
        verdict_h  = 70                    # phần phán quyết
        padding    = self.PANEL_PAD * 2

        return header_h + heatmap_h + sep_h + bars_h + verdict_h + padding
