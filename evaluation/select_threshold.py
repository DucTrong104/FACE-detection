"""
Chọn ngưỡng SIMILARITY_THRESHOLD có căn cứ trên tập validation và báo cáo trên tập test độc lập.

Lý do thêm file này:
  - Trước đây ngưỡng 0.5 được đặt tay trong config.py, không nối với kết quả ROC/EER.
  - Chọn ngưỡng trên chính tập dùng để báo cáo là "nhìn trộm đáp án" → số liệu đẹp giả.
  - Script này: chọn ngưỡng trên VALIDATION, đóng băng ngưỡng, rồi đo FAR/FRR/TAR trên TEST.

Tiêu chí chọn ngưỡng (--criterion):
  - eer        : ngưỡng tại FAR ≈ FRR (cân bằng)
  - far        : ngưỡng NHỎ NHẤT sao cho FAR <= --target-far (ưu tiên an toàn, chuẩn
                 trong hệ thống chấm công: thà từ chối nhầm còn hơn nhận nhầm)
  - youden     : tối đa TAR - FAR (Youden's J)

Cách dùng (chạy từ thư mục gốc dự án):
  python evaluation/evaluate_recognition.py --dataset evaluation/dataset/validation --output evaluation/output/val_pairs.csv
  python evaluation/evaluate_recognition.py --dataset evaluation/dataset/test       --output evaluation/output/test_pairs.csv
  python evaluation/select_threshold.py --val evaluation/output/val_pairs.csv --test evaluation/output/test_pairs.csv --criterion far --target-far 0.001
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from loguru import logger

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Tái sử dụng hàm đã có (không viết lại logic FAR/FRR/EER → một nguồn sự thật duy nhất)
from evaluation.calculate_metrics import (  # noqa: E402
    compute_metrics_at_threshold,
    estimate_eer,
    evaluate_thresholds,
    load_pair_similarities,
)


def select_threshold(
    labels: np.ndarray,
    sims: np.ndarray,
    criterion: str = "far",
    target_far: float = 0.001,
) -> Dict[str, Optional[float]]:
    """Chọn ngưỡng trên tập validation theo tiêu chí cho trước."""
    # Dùng toàn bộ giá trị similarity duy nhất làm ngưỡng ứng viên → chính xác hơn bước 0.05
    table = evaluate_thresholds(labels, sims, step=0.01, use_unique_scores=True)
    valid = [m for m in table if m["far"] is not None and m["frr"] is not None]
    if not valid:
        raise ValueError("Tập validation phải có cả cặp genuine và impostor.")

    if criterion == "eer":
        eer = estimate_eer(valid)
        if eer is None:
            raise ValueError("Không ước lượng được EER.")
        thr = eer[1]
    elif criterion == "youden":
        best = max(valid, key=lambda m: (m["tar"] or 0.0) - (m["far"] or 0.0))
        thr = best["threshold"]
    elif criterion == "far":
        ok = [m for m in valid if m["far"] <= target_far]
        if not ok:
            raise ValueError(f"Không có ngưỡng nào đạt FAR <= {target_far}.")
        # Ngưỡng nhỏ nhất đạt FAR mục tiêu → giữ TAR cao nhất có thể
        thr = min(m["threshold"] for m in ok)
    else:
        raise ValueError(f"Tiêu chí không hỗ trợ: {criterion}")

    return compute_metrics_at_threshold(labels, sims, float(thr))


def summarize(labels: np.ndarray) -> Dict[str, int]:
    return {
        "pairs": int(len(labels)),
        "genuine": int(np.sum(labels == 1)),
        "impostor": int(np.sum(labels == 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Chọn ngưỡng trên validation, báo cáo trên test")
    parser.add_argument("--val", required=True, help="CSV cặp similarity của tập VALIDATION")
    parser.add_argument("--test", help="CSV cặp similarity của tập TEST (độc lập)")
    parser.add_argument("--criterion", choices=["far", "eer", "youden"], default="far")
    parser.add_argument("--target-far", type=float, default=0.001, help="FAR mục tiêu khi --criterion far")
    parser.add_argument(
        "--output",
        default=str(BASE_DIR / "evaluation" / "output" / "threshold_report.json"),
        help="File JSON lưu kết quả để dán vào báo cáo/README",
    )
    args = parser.parse_args()

    try:
        val_labels, val_sims = load_pair_similarities(Path(args.val))
        chosen = select_threshold(val_labels, val_sims, args.criterion, args.target_far)
    except (FileNotFoundError, ValueError) as exc:
        logger.error(str(exc))
        sys.exit(1)

    thr = float(chosen["threshold"])
    val_eer = estimate_eer(evaluate_thresholds(val_labels, val_sims, use_unique_scores=True))
    report: Dict[str, object] = {
        "criterion": args.criterion,
        "target_far": args.target_far if args.criterion == "far" else None,
        "threshold": round(thr, 4),
        "validation": {**summarize(val_labels), **chosen, "eer": val_eer[0] if val_eer else None},
    }

    logger.info(f"[VAL]  {summarize(val_labels)}")
    logger.success(
        f"Ngưỡng chọn ({args.criterion}) = {thr:.4f} | FAR={chosen['far']:.4%} "
        f"FRR={chosen['frr']:.4%} TAR={chosen['tar']:.4%}"
    )

    if args.test:
        try:
            test_labels, test_sims = load_pair_similarities(Path(args.test))
        except (FileNotFoundError, ValueError) as exc:
            logger.error(str(exc))
            sys.exit(1)
        # Ngưỡng ĐÃ ĐÓNG BĂNG từ validation — không tối ưu lại trên test
        test_m = compute_metrics_at_threshold(test_labels, test_sims, thr)
        test_eer = estimate_eer(evaluate_thresholds(test_labels, test_sims, use_unique_scores=True))
        report["test"] = {**summarize(test_labels), **test_m, "eer": test_eer[0] if test_eer else None}
        logger.info(f"[TEST] {summarize(test_labels)}")
        far_s = f"{test_m['far']:.4%}" if test_m["far"] is not None else "n/a"
        frr_s = f"{test_m['frr']:.4%}" if test_m["frr"] is not None else "n/a"
        logger.success(f"[TEST @ {thr:.4f}] FAR={far_s} FRR={frr_s} EER={report['test']['eer']}")
    else:
        logger.warning("Chưa có --test: số liệu trên validation KHÔNG nên dùng làm kết quả cuối.")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.success(f"Đã lưu báo cáo → {out}")
    print(f"\nThêm dòng sau vào file .env để áp dụng:\nSIMILARITY_THRESHOLD={thr:.4f}")


if __name__ == "__main__":
    main()
