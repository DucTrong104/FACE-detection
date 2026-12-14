"""
Unit tests cho OLPAI v1.1.0 — Recognition Evaluation Module.

Chạy từ thư mục face_recognition_pipeline:
    python -m unittest evaluation/test_evaluation.py -v
"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from evaluation.analyze_similarity import draw_roc_curve_chart
from evaluation.calculate_metrics import (
    compute_metrics_at_threshold,
    estimate_eer,
    evaluate_thresholds,
    load_pair_similarities,
    validate_threshold_step,
)


class TestCalculateMetrics(unittest.TestCase):
    def test_manual_far_frr_tar(self):
        # 2 genuine (0.8, 0.4), 2 impostor (0.6, 0.2), threshold = 0.5
        # TP=1 (0.8>=0.5), FN=1 (0.4<0.5) -> TAR=0.5, FRR=0.5
        # FP=1 (0.6>=0.5) -> FAR=0.5
        labels = np.array([1, 1, 0, 0], dtype=np.int32)
        sims = np.array([0.8, 0.4, 0.6, 0.2], dtype=np.float64)

        m = compute_metrics_at_threshold(labels, sims, 0.5)
        self.assertEqual(m["tp"], 1)
        self.assertEqual(m["fn"], 1)
        self.assertEqual(m["fp"], 1)
        self.assertAlmostEqual(m["tar"], 0.5)
        self.assertAlmostEqual(m["frr"], 0.5)
        self.assertAlmostEqual(m["far"], 0.5)

    def test_missing_genuine_or_impostor(self):
        # Chỉ có genuine
        m_only_g = compute_metrics_at_threshold(
            np.array([1, 1]), np.array([0.8, 0.3]), 0.5
        )
        self.assertAlmostEqual(m_only_g["tar"], 0.5)
        self.assertAlmostEqual(m_only_g["frr"], 0.5)
        self.assertIsNone(m_only_g["far"])

        # Chỉ có impostor
        m_only_i = compute_metrics_at_threshold(
            np.array([0, 0]), np.array([0.8, 0.3]), 0.5
        )
        self.assertIsNone(m_only_i["tar"])
        self.assertIsNone(m_only_i["frr"])
        self.assertAlmostEqual(m_only_i["far"], 0.5)

    def test_eer_when_curves_cross_and_not_cross(self):
        # Cắt nhau: genuine=[0.8, 0.7], impostor=[0.3, 0.2] -> FAR giảm từ 1->0, FRR tăng từ 0->1
        labels_cross = np.array([1, 1, 0, 0])
        sims_cross = np.array([0.8, 0.7, 0.3, 0.2])
        metrics_cross = evaluate_thresholds(labels_cross, sims_cross, step=0.1)
        eer_cross = estimate_eer(metrics_cross)
        self.assertIsNotNone(eer_cross)
        self.assertAlmostEqual(eer_cross[0], 0.0, places=4)

        # Không cắt nhau (fallback ước lượng xấp xỉ)
        metrics_no_cross = [
            {"threshold": 0.2, "far": 0.8, "frr": 0.1, "tar": 0.9},
            {"threshold": 0.8, "far": 0.6, "frr": 0.2, "tar": 0.8},
        ]
        eer_nc = estimate_eer(metrics_no_cross)
        self.assertIsNotNone(eer_nc)
        self.assertAlmostEqual(eer_nc[0], 0.4, places=4)
        self.assertAlmostEqual(eer_nc[1], 0.8, places=4)

        # Khớp chính xác FAR == FRR tại điểm cuối cùng
        metrics_last_exact = [
            {"threshold": 0.0, "far": 1.0, "frr": 0.0, "tar": 1.0},
            {"threshold": 0.5, "far": 0.25, "frr": 0.25, "tar": 0.75},
        ]
        eer_last = estimate_eer(metrics_last_exact)
        self.assertEqual(eer_last, (0.25, 0.5))

    def test_roc_boundary_and_save_failure(self):
        # ROC không bắt buộc đi qua (0,0) hay (1,1)
        metrics = [
            {"threshold": 0.2, "far": 0.8, "frr": 0.1, "tar": 0.9},
            {"threshold": 0.8, "far": 0.1, "frr": 0.4, "tar": 0.6},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "roc.png"
            self.assertTrue(draw_roc_curve_chart(metrics, (0.2, 0.5), out_path))
            self.assertTrue(out_path.exists())

            with patch("evaluation.analyze_similarity.cv2.imwrite", return_value=False):
                self.assertFalse(draw_roc_curve_chart(metrics, (0.2, 0.5), out_path))

    def test_invalid_threshold_steps(self):
        for bad_step in [0.0, -0.1, 1.5, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                validate_threshold_step(bad_step)

        self.assertEqual(validate_threshold_step(0.05), 0.05)
        self.assertEqual(validate_threshold_step(1.0), 1.0)

    def test_csv_validation_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1. File rỗng
            empty_csv = tmp_dir / "empty.csv"
            empty_csv.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_pair_similarities(empty_csv)

            # 2. Chỉ có header, không có dòng dữ liệu
            header_only = tmp_dir / "header_only.csv"
            header_only.write_text("label,similarity\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_pair_similarities(header_only)

            # 3. Thiếu cột bắt buộc
            missing_col = tmp_dir / "missing_col.csv"
            missing_col.write_text("label,score\n1,0.8\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_pair_similarities(missing_col)

            # 4. Nhãn không hợp lệ (không phải 0 hoặc 1)
            bad_label = tmp_dir / "bad_label.csv"
            bad_label.write_text("label,similarity\n2,0.8\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_pair_similarities(bad_label)

            # 5. Similarity không phải số / NaN / Inf
            for bad_sim in ["abc", "nan", "inf", "-inf"]:
                bad_sim_csv = tmp_dir / f"bad_sim_{bad_sim}.csv"
                bad_sim_csv.write_text(f"label,similarity\n1,{bad_sim}\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_pair_similarities(bad_sim_csv)


if __name__ == "__main__":
    unittest.main()
