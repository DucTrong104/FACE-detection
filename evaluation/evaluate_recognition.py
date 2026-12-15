"""
OLPAI v1.1.0 — Script trích xuất embedding và tính cosine similarity theo cặp.

Cách dùng:
    python evaluation/evaluate_recognition.py --dataset evaluation/dataset --output evaluation/output/pair_similarities.csv
"""

import argparse
import csv
import os
import sys
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from loguru import logger

# Đảm bảo import được core.* dù chạy từ thư mục gốc hay thư mục evaluation/
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.face_detector import FaceDetector
from core.face_recognizer import FaceRecognizer

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_dataset_images(dataset_dir: Path) -> Dict[str, List[Path]]:
    """Quét thư mục dataset theo cấu trúc dataset/<person_id>/<image>."""
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise FileNotFoundError(f"Thư mục dataset không tồn tại: {dataset_dir}")

    persons: Dict[str, List[Path]] = {}
    for person_dir in sorted(dataset_dir.iterdir()):
        if not person_dir.is_dir():
            continue
        images = sorted(
            p for p in person_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if images:
            persons[person_dir.name] = images
        else:
            logger.warning(f"Thư mục '{person_dir.name}' không có ảnh hợp lệ, bỏ qua.")
    return persons


def extract_dataset_embeddings(
    persons: Dict[str, List[Path]],
    detector: FaceDetector,
    recognizer: FaceRecognizer,
) -> Tuple[List[Tuple[str, str, np.ndarray]], Dict[str, int]]:
    """
    Trích xuất embedding cho từng ảnh hợp lệ.
    Bỏ qua ảnh lỗi, không có mặt, hoặc có nhiều hơn 1 khuôn mặt.
    """
    embeddings: List[Tuple[str, str, np.ndarray]] = []
    stats = {
        "total_images": 0,
        "valid_embeddings": 0,
        "invalid_images": 0,
        "no_face": 0,
        "multiple_faces": 0,
        "embedding_failed": 0,
    }

    for person_id, img_paths in persons.items():
        for img_path in img_paths:
            stats["total_images"] += 1
            image = cv2.imread(str(img_path))
            if image is None or image.size == 0:
                logger.warning(f"[SKIP] Không đọc được ảnh: {img_path}")
                stats["invalid_images"] += 1
                continue

            faces = detector.detect(image)
            if len(faces) == 0:
                logger.warning(f"[SKIP] Không phát hiện khuôn mặt: {img_path}")
                stats["no_face"] += 1
                continue

            if len(faces) > 1:
                logger.warning(
                    f"[SKIP] Phát hiện {len(faces)} khuôn mặt trong ảnh (bỏ qua để tránh chọn nhầm): {img_path}"
                )
                stats["multiple_faces"] += 1
                continue

            face_emb = recognizer.extract_embedding(image, faces[0])
            if face_emb is None:
                logger.warning(f"[SKIP] Lỗi trích xuất embedding: {img_path}")
                stats["embedding_failed"] += 1
                continue

            # [FIX] Trước đây dùng face_emb.vector → AttributeError vì FaceEmbedding
            # chỉ có thuộc tính .embedding. Sửa lại để evaluator chạy được và
            # README không còn mâu thuẫn ("FAR/FRR/EER đã xong" nhưng thực tế crash).
            embeddings.append((person_id, img_path.name, face_emb.embedding))
            stats["valid_embeddings"] += 1

    return embeddings, stats


def generate_pairs_and_similarities(
    embeddings: List[Tuple[str, str, np.ndarray]],
) -> List[Dict[str, object]]:
    """Tạo toàn bộ cặp genuine (cùng người) và impostor (khác người), tính cosine similarity."""
    rows: List[Dict[str, object]] = []
    for (p1, img1, v1), (p2, img2, v2) in combinations(embeddings, 2):
        # Vector đã L2-normalize trong FaceRecognizer -> dot product = cosine similarity
        sim = float(np.dot(v1, v2))
        label = 1 if p1 == p2 else 0
        rows.append({
            "person_1": p1,
            "image_1": img1,
            "person_2": p2,
            "image_2": img2,
            "label": label,
            "similarity": round(sim, 6),
        })
    return rows


def save_pairs_csv(rows: List[Dict[str, object]], output_csv: Path) -> None:
    """Lưu kết quả similarity theo cặp ra file CSV."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["person_1", "image_1", "person_2", "image_2", "label", "similarity"]
    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="OLPAI v1.1.0 — Đánh giá nhận diện theo cặp")
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(BASE_DIR / "evaluation" / "dataset"),
        help="Đường dẫn thư mục dataset (mỗi người 1 thư mục con)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(BASE_DIR / "evaluation" / "output" / "pair_similarities.csv"),
        help="Đường dẫn file CSV đầu ra",
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    output_csv = Path(args.output)

    persons = collect_dataset_images(dataset_dir)
    if not persons:
        logger.error(f"Không tìm thấy dữ liệu hợp lệ trong {dataset_dir}")
        sys.exit(1)

    logger.info(f"Tìm thấy {len(persons)} người trong dataset: {dataset_dir}")

    # Khởi tạo model 1 lần duy nhất, tái sử dụng cơ chế load của core
    detector = FaceDetector()
    detector.initialize()
    recognizer = FaceRecognizer()
    recognizer.initialize()

    embeddings, stats = extract_dataset_embeddings(persons, detector, recognizer)
    logger.info(
        f"Trích xuất xong: {stats['valid_embeddings']}/{stats['total_images']} ảnh hợp lệ | "
        f"invalid={stats['invalid_images']}, no_face={stats['no_face']}, multi_face={stats['multiple_faces']}"
    )

    if len(embeddings) < 2:
        logger.error("Cần ít nhất 2 ảnh hợp lệ để tạo cặp đánh giá.")
        sys.exit(1)

    rows = generate_pairs_and_similarities(embeddings)
    genuine_count = sum(1 for r in rows if r["label"] == 1)
    impostor_count = len(rows) - genuine_count

    save_pairs_csv(rows, output_csv)
    logger.success(
        f"Đã lưu {len(rows)} cặp (genuine={genuine_count}, impostor={impostor_count}) → {output_csv}"
    )


if __name__ == "__main__":
    main()
