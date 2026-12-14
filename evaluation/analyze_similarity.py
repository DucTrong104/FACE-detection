"""
OLPAI v1.1.0 — Phân tích phân phối similarity và vẽ biểu đồ (Distribution + ROC).

Sử dụng OpenCV + NumPy để vẽ biểu đồ PNG, không cần cài thêm thư viện ngoài.

Cách dùng:
    python evaluation/analyze_similarity.py --input evaluation/output/pair_similarities.csv --output-dir evaluation/output
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from loguru import logger

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from evaluation.calculate_metrics import (
    estimate_eer,
    evaluate_thresholds,
    load_pair_similarities,
)


def compute_distribution_stats(values: np.ndarray) -> Optional[Dict[str, float]]:
    """Tính các chỉ số thống kê cơ bản cho một tập similarity."""
    if values.size == 0:
        return None
    return {
        "count": int(values.size),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
    }


def draw_similarity_distribution_chart(
    genuine_sims: np.ndarray,
    impostor_sims: np.ndarray,
    output_path: Path,
) -> None:
    """Vẽ biểu đồ phân phối cosine similarity (Genuine vs Impostor) bằng OpenCV."""
    w, h = 900, 540
    pad_l, pad_r, pad_t, pad_b = 80, 40, 60, 70
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    canvas = np.full((h, w, 3), 255, dtype=np.uint8)

    bins = np.linspace(-0.2, 1.0, 25)
    g_hist, _ = np.histogram(genuine_sims, bins=bins) if genuine_sims.size > 0 else (np.zeros(len(bins) - 1), bins)
    i_hist, _ = np.histogram(impostor_sims, bins=bins) if impostor_sims.size > 0 else (np.zeros(len(bins) - 1), bins)

    max_count = max(int(np.max(g_hist)), int(np.max(i_hist)), 1)

    # Lưới ngang
    for k in range(5):
        y = pad_t + int(plot_h * k / 4)
        cv2.line(canvas, (pad_l, y), (w - pad_r, y), (230, 230, 230), 1)
        val = int(round(max_count * (4 - k) / 4))
        cv2.putText(canvas, str(val), (20, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1)

    # Vẽ cột histogram
    n_bins = len(bins) - 1
    bin_w = plot_w / n_bins
    for idx in range(n_bins):
        x0 = int(pad_l + idx * bin_w)
        x1 = int(pad_l + (idx + 1) * bin_w) - 2
        mid = (x0 + x1) // 2

        if i_hist[idx] > 0:
            ih = int((i_hist[idx] / max_count) * plot_h)
            cv2.rectangle(canvas, (x0, pad_t + plot_h - ih), (mid, pad_t + plot_h), (70, 70, 220), -1)

        if g_hist[idx] > 0:
            gh = int((g_hist[idx] / max_count) * plot_h)
            cv2.rectangle(canvas, (mid, pad_t + plot_h - gh), (x1, pad_t + plot_h), (60, 170, 70), -1)

    # Trục X, Y
    cv2.line(canvas, (pad_l, pad_t), (pad_l, pad_t + plot_h), (40, 40, 40), 2)
    cv2.line(canvas, (pad_l, pad_t + plot_h), (w - pad_r, pad_t + plot_h), (40, 40, 40), 2)

    for tick in [-0.2, 0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]:
        tx = int(pad_l + ((tick - (-0.2)) / 1.2) * plot_w)
        cv2.line(canvas, (tx, pad_t + plot_h), (tx, pad_t + plot_h + 6), (40, 40, 40), 1)
        cv2.putText(canvas, f"{tick:.1f}", (tx - 12, pad_t + plot_h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1)

    # Tiêu đề & chú thích
    cv2.putText(canvas, "Cosine Similarity Distribution (Genuine vs Impostor)", (pad_l, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2)
    cv2.putText(canvas, "Cosine Similarity", (pad_l + plot_w // 2 - 60, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1)

    cv2.rectangle(canvas, (w - 220, 70), (w - 200, 86), (60, 170, 70), -1)
    cv2.putText(canvas, "Genuine", (w - 192, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1)
    cv2.rectangle(canvas, (w - 220, 96), (w - 200, 112), (70, 70, 220), -1)
    cv2.putText(canvas, "Impostor", (w - 192, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)


def draw_roc_curve_chart(
    metrics_list: List[Dict[str, Optional[float]]],
    eer_info: Optional[tuple],
    output_path: Path,
) -> bool:
    """Vẽ đường cong ROC (FAR vs TAR). Trả về False nếu thiếu dữ liệu."""
    points = [
        (m["far"], m["tar"])
        for m in metrics_list
        if m["far"] is not None and m["tar"] is not None
    ]
    if len(points) < 2:
        return False

    points.sort(key=lambda p: (p[0], p[1]))

    w, h = 720, 620
    pad_l, pad_r, pad_t, pad_b = 80, 40, 60, 70
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    canvas = np.full((h, w, 3), 255, dtype=np.uint8)

    # Lưới
    for k in range(6):
        val = k / 5.0
        x = pad_l + int(val * plot_w)
        y = pad_t + plot_h - int(val * plot_h)
        cv2.line(canvas, (x, pad_t), (x, pad_t + plot_h), (235, 235, 235), 1)
        cv2.line(canvas, (pad_l, y), (pad_l + plot_w, y), (235, 235, 235), 1)
        cv2.putText(canvas, f"{val:.1f}", (x - 12, pad_t + plot_h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)
        cv2.putText(canvas, f"{val:.1f}", (35, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)

    # Đường chéo random baseline
    cv2.line(canvas, (pad_l, pad_t + plot_h), (pad_l + plot_w, pad_t), (180, 180, 180), 1, cv2.LINE_AA)

    # Đường ROC
    px_pts = [
        (pad_l + int(far * plot_w), pad_t + plot_h - int(tar * plot_h))
        for far, tar in points
    ]
    for i in range(len(px_pts) - 1):
        cv2.line(canvas, px_pts[i], px_pts[i + 1], (200, 90, 20), 2, cv2.LINE_AA)

    # Điểm EER
    if eer_info is not None:
        eer_val, eer_thr = eer_info
        ex = pad_l + int(eer_val * plot_w)
        ey = pad_t + plot_h - int((1.0 - eer_val) * plot_h)
        cv2.circle(canvas, (ex, ey), 6, (0, 0, 220), -1)
        cv2.putText(
            canvas,
            f"EER={eer_val:.3f} (thr={eer_thr:.2f})",
            (min(ex + 10, w - 230), max(ey - 10, pad_t + 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 200),
            1,
        )

    cv2.line(canvas, (pad_l, pad_t), (pad_l, pad_t + plot_h), (40, 40, 40), 2)
    cv2.line(canvas, (pad_l, pad_t + plot_h), (pad_l + plot_w, pad_t + plot_h), (40, 40, 40), 2)

    cv2.putText(canvas, "ROC Curve (FAR vs TAR)", (pad_l, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2)
    cv2.putText(canvas, "False Acceptance Rate (FAR)", (pad_l + plot_w // 2 - 100, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 40, 40), 1)
    cv2.putText(canvas, "TAR", (15, pad_t + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 40, 40), 1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(output_path), canvas)
    return bool(ok)


def write_summary_report(
    genuine_stats: Optional[Dict[str, float]],
    impostor_stats: Optional[Dict[str, float]],
    eer_info: Optional[tuple],
    output_path: Path,
) -> None:
    """Lưu báo cáo tóm tắt phân tích similarity ra file text."""
    lines = ["OLPAI v1.1.0 — BÁO CÁO PHÂN TÍCH SIMILARITY", "=" * 50]
    if genuine_stats:
        lines.append(
            f"Genuine  (cùng người): n={genuine_stats['count']}, "
            f"mean={genuine_stats['mean']:.4f}, std={genuine_stats['std']:.4f}, "
            f"min={genuine_stats['min']:.4f}, max={genuine_stats['max']:.4f}"
        )
    else:
        lines.append("Genuine  (cùng người): không có dữ liệu.")

    if impostor_stats:
        lines.append(
            f"Impostor (khác người): n={impostor_stats['count']}, "
            f"mean={impostor_stats['mean']:.4f}, std={impostor_stats['std']:.4f}, "
            f"min={impostor_stats['min']:.4f}, max={impostor_stats['max']:.4f}"
        )
    else:
        lines.append("Impostor (khác người): không có dữ liệu.")

    if eer_info is not None:
        lines.append(f"EER ước lượng: {eer_info[0]:.4f} tại threshold ≈ {eer_info[1]:.4f}")
    else:
        lines.append("EER ước lượng: không đủ dữ liệu để tính.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="OLPAI v1.1.0 — Phân tích phân phối similarity & vẽ biểu đồ")
    parser.add_argument(
        "--input",
        type=str,
        default=str(BASE_DIR / "evaluation" / "output" / "pair_similarities.csv"),
        help="File CSV kết quả similarity theo cặp",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(BASE_DIR / "evaluation" / "output"),
        help="Thư mục lưu biểu đồ và báo cáo",
    )
    args = parser.parse_args()

    try:
        labels, sims = load_pair_similarities(Path(args.input))
    except (FileNotFoundError, ValueError) as exc:
        logger.error(f"Lỗi đầu vào: {exc}")
        sys.exit(1)

    genuine_sims = sims[labels == 1]
    impostor_sims = sims[labels == 0]

    genuine_stats = compute_distribution_stats(genuine_sims)
    impostor_stats = compute_distribution_stats(impostor_sims)

    metrics_list = evaluate_thresholds(labels, sims, step=0.02, use_unique_scores=True)
    eer_info = estimate_eer(metrics_list)

    out_dir = Path(args.output_dir)
    dist_chart = out_dir / "similarity_distribution.png"
    roc_chart = out_dir / "roc_curve.png"
    report_txt = out_dir / "evaluation_report.txt"

    draw_similarity_distribution_chart(genuine_sims, impostor_sims, dist_chart)
    logger.success(f"Đã lưu biểu đồ phân phối → {dist_chart}")

    if draw_roc_curve_chart(metrics_list, eer_info, roc_chart):
        logger.success(f"Đã lưu đường cong ROC → {roc_chart}")
    else:
        logger.warning("Không đủ cả genuine và impostor để vẽ đường cong ROC.")

    write_summary_report(genuine_stats, impostor_stats, eer_info, report_txt)
    logger.success(f"Đã lưu báo cáo tóm tắt → {report_txt}")


if __name__ == "__main__":
    main()
