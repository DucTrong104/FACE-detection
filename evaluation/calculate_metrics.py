"""
OLPAI v1.1.0 — Tính toán FAR, FRR, TAR và ước lượng EER theo nhiều ngưỡng similarity.

Cách dùng:
    python evaluation/calculate_metrics.py --input evaluation/output/pair_similarities.csv --output evaluation/output/metrics_by_threshold.csv
"""

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

BASE_DIR = Path(__file__).resolve().parent.parent
REQUIRED_COLUMNS = {"label", "similarity"}


def validate_threshold_step(step: float) -> float:
    """Kiểm tra bước nhảy ngưỡng hợp lệ: 0 < step <= 1."""
    if not isinstance(step, (int, float)) or math.isnan(step) or math.isinf(step):
        raise ValueError(f"Bước nhảy ngưỡng không hợp lệ: {step}. Phải là số thực trong khoảng (0, 1].")
    if step <= 0.0 or step > 1.0:
        raise ValueError(f"Bước nhảy ngưỡng ({step}) phải lớn hơn 0 và nhỏ hơn hoặc bằng 1.")
    return float(step)


def load_pair_similarities(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Đọc và kiểm tra tính hợp lệ của nhãn (0/1) và cosine similarity từ file CSV.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file CSV: {csv_path}")

    labels: List[int] = []
    sims: List[float] = []

    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"File CSV rỗng hoặc thiếu dòng tiêu đề: {csv_path}")

        missing_cols = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing_cols:
            raise ValueError(
                f"File CSV thiếu cột bắt buộc {sorted(missing_cols)}. "
                f"Cột hiện có: {reader.fieldnames}"
            )

        for row_idx, row in enumerate(reader, start=2):
            raw_label = (row.get("label") or "").strip()
            if raw_label not in {"0", "1"}:
                raise ValueError(
                    f"Dòng {row_idx}: nhãn không hợp lệ '{raw_label}'. Chỉ chấp nhận 0 (impostor) hoặc 1 (genuine)."
                )

            raw_sim = (row.get("similarity") or "").strip()
            try:
                sim_val = float(raw_sim)
            except ValueError as exc:
                raise ValueError(
                    f"Dòng {row_idx}: giá trị similarity không phải số ('{raw_sim}')."
                ) from exc

            if math.isnan(sim_val) or math.isinf(sim_val):
                raise ValueError(
                    f"Dòng {row_idx}: giá trị similarity không hợp lệ ({raw_sim}); không chấp nhận NaN hoặc Inf."
                )

            labels.append(int(raw_label))
            sims.append(sim_val)

    if not labels:
        raise ValueError(f"File CSV không có dữ liệu cặp nào: {csv_path}")

    return np.array(labels, dtype=np.int32), np.array(sims, dtype=np.float64)


def compute_metrics_at_threshold(
    labels: np.ndarray,
    sims: np.ndarray,
    threshold: float,
) -> Dict[str, Optional[float]]:
    """Tính FAR, FRR, TAR tại một ngưỡng similarity cụ thể."""
    genuine_mask = labels == 1
    impostor_mask = labels == 0

    n_genuine = int(np.sum(genuine_mask))
    n_impostor = int(np.sum(impostor_mask))

    preds = sims >= threshold

    tp = int(np.sum(preds & genuine_mask))
    fn = int(np.sum((~preds) & genuine_mask))
    fp = int(np.sum(preds & impostor_mask))

    tar = tp / n_genuine if n_genuine > 0 else None
    frr = fn / n_genuine if n_genuine > 0 else None
    far = fp / n_impostor if n_impostor > 0 else None

    return {
        "threshold": round(float(threshold), 6),
        "far": round(far, 6) if far is not None else None,
        "frr": round(frr, 6) if frr is not None else None,
        "tar": round(tar, 6) if tar is not None else None,
        "tp": tp,
        "fn": fn,
        "fp": fp,
    }


def evaluate_thresholds(
    labels: np.ndarray,
    sims: np.ndarray,
    step: float = 0.05,
    use_unique_scores: bool = False,
) -> List[Dict[str, Optional[float]]]:
    """
    Đánh giá trên dải ngưỡng từ 0.0 đến 1.0 theo bước nhảy `step`,
    hoặc theo các giá trị similarity duy nhất (khi `use_unique_scores=True`)
    để ước lượng ROC/EER chính xác hơn.
    """
    validate_threshold_step(step)
    if use_unique_scores:
        unique_vals = np.unique(np.clip(sims, 0.0, 1.0))
        thresholds = np.unique(np.concatenate(([0.0], unique_vals, [1.0])))
    else:
        thresholds = np.arange(0.0, 1.0 + step / 2.0, step)
        thresholds = np.clip(thresholds, 0.0, 1.0)
    return [compute_metrics_at_threshold(labels, sims, float(t)) for t in thresholds]


def estimate_eer(metrics_list: List[Dict[str, Optional[float]]]) -> Optional[Tuple[float, float]]:
    """
    Ước lượng Equal Error Rate (EER) và ngưỡng tại điểm FAR ≈ FRR.

    Lưu ý: EER là giá trị ước lượng dựa trên nội suy tuyến tính giữa các ngưỡng
    rời rạc (hoặc các điểm similarity duy nhất). Trả về None nếu thiếu nhóm
    genuine hoặc impostor.
    """
    valid = [m for m in metrics_list if m["far"] is not None and m["frr"] is not None]
    if len(valid) < 2:
        return None

    # Kiểm tra khớp chính xác FAR == FRR tại mọi điểm hợp lệ (bao gồm điểm cuối)
    for m in valid:
        if m["far"] == m["frr"]:
            return round(float(m["far"]), 6), round(float(m["threshold"]), 6)

    diffs = [m["far"] - m["frr"] for m in valid]
    for i in range(len(valid) - 1):
        d1, d2 = diffs[i], diffs[i + 1]
        if (d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0):
            alpha = abs(d1) / (abs(d1) + abs(d2))
            eer = valid[i]["far"] + alpha * (valid[i + 1]["far"] - valid[i]["far"])
            thr = valid[i]["threshold"] + alpha * (valid[i + 1]["threshold"] - valid[i]["threshold"])
            return round(float(eer), 6), round(float(thr), 6)

    # Fallback: ước lượng xấp xỉ khi hai đường không cắt nhau (không phải giao điểm thực)
    best = min(valid, key=lambda m: abs(m["far"] - m["frr"]))
    eer = (best["far"] + best["frr"]) / 2.0
    return round(float(eer), 6), round(float(best["threshold"]), 6)


def save_metrics_csv(metrics_list: List[Dict[str, Optional[float]]], output_csv: Path) -> None:
    """Lưu bảng chỉ số theo ngưỡng ra file CSV."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["threshold", "far", "frr", "tar", "tp", "fn", "fp"]
    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics_list)


def main() -> None:
    parser = argparse.ArgumentParser(description="OLPAI v1.1.0 — Tính FAR, FRR, TAR, EER (ước lượng)")
    parser.add_argument(
        "--input",
        type=str,
        default=str(BASE_DIR / "evaluation" / "output" / "pair_similarities.csv"),
        help="File CSV kết quả similarity theo cặp",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(BASE_DIR / "evaluation" / "output" / "metrics_by_threshold.csv"),
        help="File CSV lưu bảng chỉ số theo ngưỡng",
    )
    parser.add_argument("--step", type=float, default=0.05, help="Bước nhảy ngưỡng trong khoảng (0, 1] (mặc định 0.05)")
    parser.add_argument(
        "--unique-thresholds",
        action="store_true",
        help="Dùng các giá trị similarity duy nhất làm ngưỡng ứng viên để ước lượng ROC/EER chi tiết hơn",
    )
    args = parser.parse_args()

    try:
        validate_threshold_step(args.step)
        labels, sims = load_pair_similarities(Path(args.input))
        metrics_list = evaluate_thresholds(
            labels,
            sims,
            step=args.step,
            use_unique_scores=args.unique_thresholds,
        )
        save_metrics_csv(metrics_list, Path(args.output))
    except (FileNotFoundError, ValueError) as exc:
        logger.error(f"Lỗi đầu vào: {exc}")
        sys.exit(1)

    eer_info = estimate_eer(metrics_list)
    logger.info(f"Tổng số cặp: {len(labels)} (genuine={int(np.sum(labels == 1))}, impostor={int(np.sum(labels == 0))})")
    if eer_info is not None:
        logger.info(f"EER ước lượng: {eer_info[0]:.4f} tại threshold ≈ {eer_info[1]:.4f}")
    else:
        logger.warning("Không đủ dữ liệu (thiếu genuine hoặc impostor) để ước lượng EER.")

    logger.success(f"Đã lưu bảng metrics → {args.output}")


if __name__ == "__main__":
    main()
