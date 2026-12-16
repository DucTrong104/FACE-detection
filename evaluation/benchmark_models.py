"""
[ADD] Benchmark tốc độ (latency/FPS) cho các gói model InsightFace trên CPU/GPU.

Lý do thêm file này:
  - Hệ thống mới chỉ dùng buffalo_l mà chưa có số liệu giải thích lựa chọn.
  - Báo cáo BTL cần so sánh: buffalo_l (chính xác hơn, nặng) vs buffalo_s (nhẹ, nhanh),
    trên CPU và GPU → bảng FPS + kết hợp với EER từ evaluation để chọn trade-off.

Cách dùng (chạy từ thư mục gốc, mỗi lệnh 1 cấu hình; kết quả được NỐI vào cùng 1 CSV):
  python evaluation/benchmark_models.py --model buffalo_l --images evaluation/dataset/test
  python evaluation/benchmark_models.py --model buffalo_s --images evaluation/dataset/test
  python evaluation/benchmark_models.py --model buffalo_l --images evaluation/dataset/test --provider CPU
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark latency/FPS cho model InsightFace")
    p.add_argument("--model", default="buffalo_l", help="buffalo_l | buffalo_s | buffalo_sc | antelopev2 ...")
    p.add_argument("--images", required=True, help="Thư mục ảnh (quét đệ quy)")
    p.add_argument("--provider", choices=["AUTO", "CPU", "CUDA", "DML"], default="AUTO")
    p.add_argument("--det-size", type=int, default=None, help="Override DET_SIZE (vd 320, 480, 640)")
    p.add_argument("--warmup", type=int, default=5, help="Số ảnh chạy nóng máy, không tính giờ")
    p.add_argument("--limit", type=int, default=200, help="Số ảnh tối đa đo")
    p.add_argument("--output", default=str(BASE_DIR / "evaluation" / "output" / "benchmark.csv"))
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Phải đặt biến môi trường TRƯỚC khi import core.config (config đọc env lúc import)
    os.environ["INSIGHTFACE_MODEL"] = args.model
    if args.provider != "AUTO":
        os.environ["FORCE_PROVIDER"] = args.provider
    if args.det_size:
        os.environ["DET_SIZE"] = str(args.det_size)

    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))

    import cv2
    import numpy as np
    from loguru import logger
    from core.config import config
    from core.face_detector import FaceDetector
    from core.face_recognizer import FaceRecognizer

    paths = sorted(p for p in Path(args.images).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        logger.error(f"Không có ảnh trong {args.images}")
        sys.exit(1)
    images = [img for img in (cv2.imread(str(p)) for p in paths[: args.limit + args.warmup]) if img is not None]

    det = FaceDetector()
    det.initialize()
    rec = FaceRecognizer()
    rec.initialize()

    for img in images[: args.warmup]:
        for f in det.detect(img):
            rec.extract_embedding(img, f)

    det_ms, emb_ms, total_ms, n_faces = [], [], [], 0
    for img in images[args.warmup:]:
        t0 = time.perf_counter()
        faces = det.detect(img)
        t1 = time.perf_counter()
        for f in faces:
            te = time.perf_counter()
            rec.extract_embedding(img, f)
            emb_ms.append((time.perf_counter() - te) * 1000)
        t2 = time.perf_counter()
        det_ms.append((t1 - t0) * 1000)
        total_ms.append((t2 - t0) * 1000)
        n_faces += len(faces)

    if not total_ms:
        logger.error("Không đủ ảnh để đo (tăng --limit hoặc giảm --warmup).")
        sys.exit(1)

    row = {
        "model": args.model,
        "provider": config.ACTIVE_PROVIDER,
        "det_size": config.DET_SIZE,
        "images": len(total_ms),
        "faces": n_faces,
        "det_ms_mean": round(float(np.mean(det_ms)), 2),
        "det_ms_p95": round(float(np.percentile(det_ms, 95)), 2),
        "emb_ms_per_face": round(float(np.mean(emb_ms)), 2) if emb_ms else None,
        "frame_ms_mean": round(float(np.mean(total_ms)), 2),
        "fps": round(1000.0 / float(np.mean(total_ms)), 2),
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new_file:
            w.writeheader()
        w.writerow(row)

    logger.success(" | ".join(f"{k}={v}" for k, v in row.items()))
    logger.success(f"Đã nối kết quả → {out}")


if __name__ == "__main__":
    main()
