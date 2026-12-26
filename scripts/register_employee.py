"""
Script đăng ký và quản lý dữ liệu sinh trắc học nhân viên.

Có 3 chế độ đăng ký:
  1. Từ thư mục ảnh sẵn có (folder)
  2. Chụp trực tiếp từ camera (camera)
  3. Hàng loạt từ cấu trúc thư mục chuẩn `<employee_id>__<ten_nhan_vien>` (batch)

Cách dùng:
  # Chế độ 1: Từ thư mục ảnh
  python scripts/register_employee.py --mode folder --id EMP001 --name "Nguyễn Văn A" --folder data/employees/EMP001

  # Chế độ 2: Chụp từ camera (mặc định không lưu ảnh thô ra đĩa)
  python scripts/register_employee.py --mode camera --id EMP001 --name "Nguyễn Văn A" --samples 5

  # Chế độ 3: Hàng loạt (cấu trúc: data/employees/<employee_id>__<ten_nhan_vien>/)
  python scripts/register_employee.py --mode batch --root data/employees

  # Xem danh sách đã đăng ký
  python scripts/register_employee.py --list

  # Xóa nhân viên (xóa cả vector Qdrant và thư mục ảnh thô nếu có, giữ lịch sử chấm công)
  python scripts/register_employee.py --delete --id EMP001
"""

import argparse
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

# Thêm thư mục gốc vào sys.path để import core.*
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
from loguru import logger
from tqdm import tqdm

from core.config import config
from core.face_quality import count_identity_groups, face_sharpness
from core.font_utils import put_text_box_vi, put_text_vi
from core.pipeline import FaceRecognitionPipeline, delete_employee_images
from core.validation import (
    BATCH_FOLDER_DELIMITER,
    normalize_employee_id,
    parse_batch_folder_name,
    validate_employee_id,
    validate_full_name,
    validate_sample_count,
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
    str(Path(config.LOGS_DIR) / "register_{time:YYYY-MM-DD}.log"),
    rotation="1 day",
    retention="7 days",
    level="DEBUG",
)

POSE_GUIDES = [
    "Mẫu 1: Nhìn THẲNG vào camera",
    "Mẫu 2: Nghiêng nhẹ mặt sang TRÁI",
    "Mẫu 3: Nghiêng nhẹ mặt sang PHẢI",
    "Mẫu 4: Ngước nhẹ mặt LÊN trên",
    "Mẫu 5: Cúi nhẹ mặt XUỐNG dưới",
]

_SAMPLE_FILE_RE = re.compile(r"^sample_(\d+)\.jpg$", re.IGNORECASE)


def _write_register_error(detail: str) -> None:
    """Ghi thông báo lỗi chi tiết cho tiến trình cha (start.py) nếu được yêu cầu."""
    err_file = os.environ.get("OLPAI_REGISTER_ERROR_FILE")
    if not err_file:
        return
    try:
        Path(err_file).write_text(detail.strip(), encoding="utf-8")
    except OSError:
        pass


def get_pose_guidance(sample_idx: int) -> str:
    """Trả về hướng dẫn tư thế khuôn mặt cho mẫu thứ `sample_idx` (0-based)."""
    if 0 <= sample_idx < len(POSE_GUIDES):
        return POSE_GUIDES[sample_idx]
    return f"Mẫu {sample_idx + 1}: Đổi góc mặt hoặc biểu cảm khác các mẫu trước"


def estimate_face_pose(landmarks: Optional[np.ndarray]) -> Optional[Tuple[float, float]]:
    """
    Ước lượng góc mặt tương đối `(yaw_ratio, pitch_ratio)` từ 5 điểm mốc SCRFD:
    [0]=mắt trái, [1]=mắt phải, [2]=mũi, [3]=miệng trái, [4]=miệng phải.
    """
    if landmarks is None:
        return None
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (5, 2) or not np.all(np.isfinite(pts)):
        return None

    left_eye, right_eye, nose, left_mouth, right_mouth = pts
    eye_dist = float(abs(right_eye[0] - left_eye[0]))
    if eye_dist < 1e-3:
        return None

    eye_cx = float((left_eye[0] + right_eye[0]) / 2.0)
    eye_cy = float((left_eye[1] + right_eye[1]) / 2.0)
    mouth_cy = float((left_mouth[1] + right_mouth[1]) / 2.0)
    vert_span = max(float(abs(mouth_cy - eye_cy)), eye_dist * 0.5)

    yaw_ratio = float((nose[0] - eye_cx) / eye_dist)
    pitch_ratio = float((nose[1] - eye_cy) / vert_span)
    return yaw_ratio, pitch_ratio


def check_sample_diversity(
    new_embedding: np.ndarray,
    existing_embeddings: Sequence[np.ndarray],
    new_pose: Optional[Tuple[float, float]] = None,
    existing_poses: Optional[Sequence[Optional[Tuple[float, float]]]] = None,
    max_similarity: Optional[float] = None,
) -> Tuple[bool, str]:
    """
    Kiểm tra mẫu khuôn mặt mới không trùng lặp hoàn toàn với các mẫu vừa chụp.

    Lưu ý:
      - `ENROLL_MAX_SAMPLE_SIMILARITY` (mặc định 0.92) là ngưỡng heuristic ban đầu, cần được
        hiệu chỉnh thêm trên tập nhân viên thực tế (có thể đặt >= 1.0 trong .env để tắt).
      - Góc mặt ước lượng từ 5 landmarks SCRFD (`new_pose`) chỉ dùng để gợi ý hướng dẫn,
        KHÔNG dùng làm điều kiện cứng để loại mẫu nhằm tránh từ chối oan.
    """
    if not existing_embeddings:
        return True, ""

    limit = (
        float(max_similarity)
        if max_similarity is not None
        else float(config.ENROLL_MAX_SAMPLE_SIMILARITY)
    )
    vec = np.asarray(new_embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return False, "Embedding không hợp lệ (vector 0)."
    vec = vec / norm

    for idx, prev in enumerate(existing_embeddings):
        pvec = np.asarray(prev, dtype=np.float32).reshape(-1)
        pnorm = float(np.linalg.norm(pvec))
        if pnorm < 1e-6:
            continue
        sim = float(np.dot(vec, pvec / pnorm))

        if sim >= limit:
            pose_hint = ""
            if (
                new_pose is not None
                and existing_poses is not None
                and idx < len(existing_poses)
                and existing_poses[idx] is not None
            ):
                py, pp = existing_poses[idx]  # type: ignore[misc]
                if math.hypot(new_pose[0] - py, new_pose[1] - pp) < 0.05:
                    pose_hint = " (góc mặt chưa thay đổi)"
            return False, (
                f"Ảnh quá giống mẫu #{idx + 1} (similarity={sim:.2f}){pose_hint}. "
                f"Vui lòng xoay/nghiêng mặt theo hướng dẫn!"
            )

    return True, ""


def get_next_sample_index(save_dir: Path) -> int:
    """Tìm chỉ số `sample_XX.jpg` tiếp theo chưa được sử dụng trong `save_dir` (bắt đầu từ 1)."""
    if not save_dir.exists() or not save_dir.is_dir():
        return 1
    max_idx = 0
    for entry in save_dir.iterdir():
        if not entry.is_file():
            continue
        m = _SAMPLE_FILE_RE.match(entry.name)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def persist_enrolled_images(
    employee_id: str,
    images: Sequence[np.ndarray],
    data_dir: Optional[str] = None,
    replace_existing: bool = False,
) -> List[Path]:
    """
    Ghi danh sách ảnh đã chụp từ bộ nhớ ra đĩa CHỈ SAU KHI đăng ký Qdrant thành công.
      - Khi `replace_existing=False`: đánh số tiếp nối (`sample_06.jpg`...), không ghi đè ảnh cũ.
      - Khi `replace_existing=True`: ghi ra file tạm trước, thành công mới xóa mẫu cũ và đổi tên.
    """
    if not images:
        return []

    ok, err = validate_employee_id(employee_id)
    if not ok:
        raise ValueError(err)
    norm_id = normalize_employee_id(employee_id)

    employees_root = (Path(data_dir or config.DATA_DIR) / "employees").resolve()
    save_dir = (employees_root / norm_id).resolve()
    if save_dir.parent != employees_root or save_dir == employees_root:
        raise ValueError(f"Đường dẫn lưu ảnh không hợp lệ: {save_dir}")

    save_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    if replace_existing:
        tmp_paths: List[Path] = []
        try:
            for idx, img in enumerate(images, start=1):
                tmp_p = save_dir / f".tmp_sample_{idx:02d}.jpg"
                if not cv2.imwrite(str(tmp_p), img):
                    raise OSError(f"Không thể ghi ảnh tạm: {tmp_p}")
                tmp_paths.append(tmp_p)

            for existing_file in list(save_dir.iterdir()):
                if existing_file.is_file() and _SAMPLE_FILE_RE.match(existing_file.name):
                    existing_file.unlink()

            for idx, tmp_p in enumerate(tmp_paths, start=1):
                final_p = save_dir / f"sample_{idx:02d}.jpg"
                os.replace(str(tmp_p), str(final_p))
                saved_paths.append(final_p)
        except Exception:
            for tmp_p in tmp_paths:
                if tmp_p.exists():
                    try:
                        tmp_p.unlink()
                    except OSError:
                        pass
            raise
    else:
        start_num = get_next_sample_index(save_dir)
        for offset, img in enumerate(images):
            img_path = save_dir / f"sample_{start_num + offset:02d}.jpg"
            if cv2.imwrite(str(img_path), img):
                saved_paths.append(img_path)

    return saved_paths


# ------------------------------------------------------------------
# Chế độ 1: Đăng ký từ thư mục ảnh
# ------------------------------------------------------------------

def register_from_folder(
    pipeline: FaceRecognitionPipeline,
    employee_id: str,
    full_name: str,
    folder_path: str,
    allow_existing: bool = False,
    replace_existing: bool = False,
) -> None:
    """Đăng ký nhân viên từ thư mục chứa ảnh."""
    logger.info(f"Đăng ký từ thư mục: {folder_path}")

    success, message = pipeline.register_from_folder(
        employee_id=employee_id,
        full_name=full_name,
        folder_path=folder_path,
        allow_existing=allow_existing,
        replace_existing=replace_existing,
    )

    if success:
        logger.success(message)
    else:
        logger.error(message)
        _write_register_error(message)
        sys.exit(1)


# ------------------------------------------------------------------
# Chế độ 2: Chụp từ camera
# ------------------------------------------------------------------

def register_from_camera(
    pipeline: FaceRecognitionPipeline,
    employee_id: str,
    full_name: str,
    num_samples: int = 5,
    save_images: bool = False,
    allow_existing: bool = False,
    replace_existing: bool = False,
) -> None:
    """
    Chụp ảnh khuôn mặt trực tiếp từ camera và đăng ký.

    Hướng dẫn:
      - Nhấn SPACE để chụp ảnh theo từng góc mặt được hướng dẫn trên màn hình
      - Nhấn Q hoặc ESC để hủy (dữ liệu cũ được giữ nguyên hoàn toàn)
    """
    ok_cnt, err_cnt = validate_sample_count(num_samples)
    if not ok_cnt:
        logger.error(err_cnt)
        _write_register_error(err_cnt)
        sys.exit(1)

    employee_id = normalize_employee_id(employee_id)
    min_score = float(pipeline.MIN_FACE_SCORE)

    cap = cv2.VideoCapture(config.CAMERA_SOURCE)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        msg = f"Không mở được camera: {config.CAMERA_SOURCE}"
        logger.error(msg)
        _write_register_error(msg)
        sys.exit(1)

    captured_images: List[np.ndarray] = []
    captured_embeddings: List[np.ndarray] = []
    captured_poses: List[Optional[Tuple[float, float]]] = []
    feedback_msg: str = ""
    feedback_until: float = 0.0

    # Tên cửa sổ OpenCV dùng ASCII để tránh lỗi mã hóa tiêu đề cửa sổ trên Windows
    window_title = f"Dang ky nhan vien - {employee_id}"

    logger.info(
        f"Camera đang mở | "
        f"Nhân viên: {full_name} ({employee_id}) | "
        f"Cần chụp: {num_samples} ảnh | Lưu ảnh thô: {'BẬT' if save_images else 'TẮT'}"
    )
    logger.info("Nhấn SPACE để chụp | Q/ESC để hủy")

    try:
        while len(captured_images) < num_samples:
            ret, frame = cap.read()
            if not ret:
                logger.error("Không đọc được frame từ camera")
                break

            display = frame.copy()
            h_img, _w_img = display.shape[:2]
            cur_idx = len(captured_images)
            remaining = num_samples - cur_idx

            faces = pipeline.detector.detect(frame, min_face_size=pipeline.MIN_FACE_SIZE)

            if len(faces) > 1:
                for f in faces:
                    fx1, fy1, fx2, fy2 = f.bbox
                    cv2.rectangle(display, (fx1, fy1), (fx2, fy2), (0, 0, 255), 2)
                bottom_msg = f"Phát hiện {len(faces)} khuôn mặt — chỉ để 1 người trong khung hình!"
                bottom_color = (0, 80, 255)
            elif faces:
                face = faces[0]
                x1, y1, x2, y2 = face.bbox
                eligible = face.score >= min_score
                color = (0, 255, 0) if eligible else (0, 165, 255)
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    display,
                    f"Score: {face.score:.2f}",
                    (x1, min(h_img - 10, y2 + 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )
                if eligible:
                    bottom_msg = f"{get_pose_guidance(cur_idx)}  [SPACE: Chụp | Q/ESC: Hủy]"
                    bottom_color = (0, 255, 255)
                else:
                    bottom_msg = (
                        f"Độ rõ khuôn mặt thấp ({face.score:.2f} < {min_score:.2f}) — "
                        f"hãy nhìn rõ và đủ sáng!"
                    )
                    bottom_color = (0, 165, 255)
            else:
                bottom_msg = "Không phát hiện khuôn mặt! Hãy đứng trước camera."
                bottom_color = (0, 80, 255)

            # Hiển thị thông tin nhân viên bằng Pillow để hỗ trợ đầy đủ dấu tiếng Việt
            put_text_box_vi(
                display,
                f"Nhân viên: {full_name} ({employee_id})",
                (10, 10),
                size=20,
                text_color=(255, 255, 255),
                bg_color=(25, 25, 25),
            )
            put_text_box_vi(
                display,
                f"Đã chụp: {cur_idx}/{num_samples} (Còn lại: {remaining} ảnh)",
                (10, 48),
                size=18,
                text_color=(0, 255, 200),
                bg_color=(25, 25, 25),
            )

            now = time.time()
            if feedback_msg and now < feedback_until:
                put_text_box_vi(
                    display,
                    feedback_msg,
                    (10, max(90, h_img - 92)),
                    size=18,
                    text_color=(0, 180, 255),
                    bg_color=(20, 20, 20),
                )

            put_text_box_vi(
                display,
                bottom_msg,
                (10, max(120, h_img - 48)),
                size=19,
                text_color=bottom_color,
                bg_color=(20, 20, 20),
            )

            cv2.imshow(window_title, display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):
                if not faces:
                    feedback_msg = "Không phát hiện khuôn mặt, chưa chụp được."
                    feedback_until = time.time() + 2.0
                    logger.warning(feedback_msg)
                    continue

                if len(faces) > 1:
                    feedback_msg = f"Phát hiện {len(faces)} khuôn mặt, chỉ để 1 người trong khung hình."
                    feedback_until = time.time() + 2.5
                    logger.warning(feedback_msg)
                    continue

                face = faces[0]
                if face.score < min_score:
                    feedback_msg = (
                        f"Chất lượng thấp (score={face.score:.2f} < {min_score:.2f}), hãy thử lại."
                    )
                    feedback_until = time.time() + 2.5
                    logger.warning(feedback_msg)
                    continue

                fe = pipeline.recognizer.extract_embedding(frame, face)
                if fe is None:
                    feedback_msg = "Không trích xuất được đặc trưng khuôn mặt, vui lòng chụp lại."
                    feedback_until = time.time() + 2.5
                    logger.warning(feedback_msg)
                    continue

                sharpness = face_sharpness(fe.aligned_face)
                if sharpness is not None and sharpness < config.ENROLL_MIN_SHARPNESS:
                    feedback_msg = "Ảnh bị mờ. Hãy giữ yên đầu và chụp lại."
                    feedback_until = time.time() + 2.5
                    logger.warning(f"{feedback_msg} (độ nét={sharpness:.0f})")
                    continue

                if count_identity_groups(
                    captured_embeddings + [fe.embedding], config.ENROLL_MIN_SAMPLE_CONSISTENCY
                ) > 1:
                    feedback_msg = "Khuôn mặt này khác với các ảnh đã chụp. Chỉ một người cho mỗi mã."
                    feedback_until = time.time() + 3.0
                    logger.warning(feedback_msg)
                    continue

                pose = estimate_face_pose(face.landmarks)
                diverse_ok, diverse_msg = check_sample_diversity(
                    fe.embedding,
                    captured_embeddings,
                    new_pose=pose,
                    existing_poses=captured_poses,
                )
                if not diverse_ok:
                    feedback_msg = diverse_msg
                    feedback_until = time.time() + 3.0
                    logger.warning(diverse_msg)
                    continue

                # Chỉ lưu tạm trong RAM; chỉ ghi ra đĩa sau khi đăng ký Qdrant thành công
                captured_images.append(frame.copy())
                captured_embeddings.append(fe.embedding)
                captured_poses.append(pose)
                feedback_msg = ""
                idx = len(captured_images)

                flash = frame.copy()
                cv2.rectangle(
                    flash,
                    (0, 0),
                    (flash.shape[1], flash.shape[0]),
                    (0, 255, 0),
                    20,
                )
                put_text_vi(
                    flash,
                    f"Đã chụp mẫu {idx}/{num_samples}",
                    (20, 30),
                    size=24,
                    color=(0, 255, 0),
                )
                cv2.imshow(window_title, flash)
                cv2.waitKey(200)

                logger.info(f"Chụp ảnh {idx}/{num_samples} thành công")

            elif key in [ord("q"), ord("Q"), 27]:
                msg = "Đã hủy đăng ký nhân viên theo yêu cầu người dùng."
                logger.warning(msg)
                _write_register_error(msg)
                sys.exit(1)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if len(captured_embeddings) < num_samples:
        msg = (
            f"Chỉ thu thập được {len(captured_embeddings)}/{num_samples} ảnh hợp lệ. "
            "Hủy đăng ký, vui lòng bắt đầu lại từ đầu."
        )
        logger.error(msg)
        _write_register_error(msg)
        sys.exit(1)

    logger.info(f"Đang đăng ký {len(captured_embeddings)}/{num_samples} mẫu embedding...")
    success, message = pipeline.register_employee(
        employee_id=employee_id,
        full_name=full_name,
        images=captured_images,
        min_samples=num_samples,
        embeddings=captured_embeddings,
        allow_existing=allow_existing,
        replace_existing=replace_existing,
    )

    if not success:
        logger.error(message)
        _write_register_error(message)
        sys.exit(1)

    if save_images:
        try:
            saved = persist_enrolled_images(
                employee_id=employee_id,
                images=captured_images,
                replace_existing=replace_existing,
            )
            logger.info(f"Đã lưu {len(saved)} ảnh mẫu vào thư mục nhân viên {employee_id}")
        except Exception as exc:
            logger.warning(f"Đăng ký vector thành công nhưng không lưu được ảnh thô: {exc}")

    logger.success(message)


# ------------------------------------------------------------------
# Chế độ 3: Đăng ký hàng loạt
# ------------------------------------------------------------------

def register_batch(
    pipeline: FaceRecognitionPipeline,
    root_folder: str,
) -> None:
    """
    Đăng ký hàng loạt từ cấu trúc thư mục dùng dấu phân cách `__`:

    data/employees/
    ├── EMP_001__Nguyen_Van_A/
    │   ├── sample_01.jpg
    │   └── sample_02.jpg
    ├── EMP002__Trần Thị B/
    │   └── ...

    Quy ước đặt tên thư mục: `<employee_id>__<ten_nhan_vien>`
    (Dùng hai dấu gạch dưới `__` để phân tách mã nhân viên có chứa `_` với họ tên).
    """
    root = Path(root_folder)
    if not root.exists() or not root.is_dir():
        logger.error(f"Thư mục không tồn tại: {root_folder}")
        sys.exit(1)

    subdirs = [d for d in root.iterdir() if d.is_dir()]
    if not subdirs:
        logger.error(f"Không tìm thấy thư mục con nào trong: {root_folder}")
        sys.exit(1)

    logger.info(
        f"Tìm thấy {len(subdirs)} thư mục nhân viên "
        f"(quy ước: <id>{BATCH_FOLDER_DELIMITER}<ten>)"
    )

    success_count = 0
    fail_count = 0

    for subdir in tqdm(sorted(subdirs), desc="Đang đăng ký"):
        ok_parse, employee_id, full_name, parse_err = parse_batch_folder_name(subdir.name)
        if not ok_parse:
            logger.warning(f"Bỏ qua '{subdir.name}': {parse_err}")
            fail_count += 1
            continue

        success, message = pipeline.register_from_folder(
            employee_id=employee_id,
            full_name=full_name,
            folder_path=str(subdir),
        )

        if success:
            logger.success(f"[OK] {employee_id} - {full_name}")
            success_count += 1
        else:
            logger.error(f"[FAIL] {employee_id} - {full_name}: {message}")
            fail_count += 1

    logger.info(
        f"\nKết quả: {success_count} thành công, {fail_count} thất bại "
        f"/ {len(subdirs)} tổng"
    )


# ------------------------------------------------------------------
# Xem danh sách đã đăng ký
# ------------------------------------------------------------------

def list_employees(pipeline: FaceRecognitionPipeline) -> None:
    """In danh sách nhân viên đã đăng ký trong Qdrant."""
    employees = pipeline.store.get_all_employees()

    if not employees:
        logger.info("Chưa có nhân viên nào được đăng ký")
        return

    print(f"\n{'='*55}")
    print(f"{'ID':<12} {'Tên':<25} {'Mẫu':>5} {'Model':<12}")
    print(f"{'-'*55}")
    for emp in sorted(employees, key=lambda e: e["employee_id"]):
        print(
            f"{emp['employee_id']:<12} "
            f"{emp['full_name']:<25} "
            f"{emp['sample_count']:>5} "
            f"{emp['model_version']:<12}"
        )
    print(f"{'='*55}")
    print(f"Tổng: {len(employees)} nhân viên | "
          f"{pipeline.store.count()} vectors\n")


# ------------------------------------------------------------------
# Xóa nhân viên
# ------------------------------------------------------------------

def delete_employee(
    pipeline: FaceRecognitionPipeline,
    employee_id: str,
) -> None:
    """
    Xóa toàn bộ dữ liệu sinh trắc học của nhân viên (vector Qdrant + thư mục ảnh thô),
    giữ nguyên lịch sử chấm công trong SQLite.
    """
    ok, err = validate_employee_id(employee_id)
    if not ok:
        logger.error(err)
        sys.exit(1)
    employee_id = normalize_employee_id(employee_id)

    points = pipeline.store.get_employee_points(employee_id)
    img_dir = (Path(config.DATA_DIR) / "employees" / employee_id).resolve()
    has_img_dir = img_dir.exists() and img_dir.is_dir()

    if not points and not has_img_dir:
        logger.error(f"Không tìm thấy dữ liệu sinh trắc học của nhân viên: {employee_id}")
        sys.exit(1)

    full_name = points[0].get("full_name", "") if points else employee_id
    logger.warning(
        f"Sắp xóa {len(points)} vector"
        + (" và thư mục ảnh thô" if has_img_dir else "")
        + f" của {full_name} ({employee_id})"
    )

    confirm = input("Xác nhận xóa? (yes/no): ").strip().lower()
    if confirm != "yes":
        logger.info("Hủy xóa")
        return

    deleted_vectors, deleted_imgs = pipeline.delete_employee_data(employee_id)
    logger.success(
        f"Đã xóa {deleted_vectors} vector"
        + (" và thư mục ảnh thô" if deleted_imgs else "")
        + f" của {employee_id} (lịch sử chấm công được giữ nguyên)"
    )


def check_duplicates(pipeline: FaceRecognitionPipeline) -> None:
    """In các cặp mã nhân viên có vẻ là cùng một khuôn mặt."""
    pairs = pipeline.store.find_duplicate_employees()
    if not pairs:
        print("Không có khuôn mặt nào bị đăng ký dưới hai mã.")
        return
    print("Các cặp mã sau có vẻ là CÙNG MỘT NGƯỜI (gây lỗi 'Ambiguous' khi chấm công):")
    for d in pairs:
        print(
            f"  {d['employee_id_1']} ({d['full_name_1']})  <->  "
            f"{d['employee_id_2']} ({d['full_name_2']})  | giống {d['similarity']:.3f}"
        )
    print("Xóa mã thừa bằng: python start.py --delete <MÃ_NV>")


# ------------------------------------------------------------------
# CLI Validation & Main
# ------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(
        description="Đăng ký và quản lý dữ liệu khuôn mặt nhân viên",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    action_group = parser.add_mutually_exclusive_group(required=True)
    action_group.add_argument(
        "--mode",
        choices=["folder", "camera", "batch"],
        help=(
            "Chế độ đăng ký:\n"
            "  folder  - từ thư mục ảnh sẵn có\n"
            "  camera  - chụp trực tiếp từ camera\n"
            "  batch   - hàng loạt từ cấu trúc <id>__<ten>"
        ),
    )
    action_group.add_argument(
        "--list",
        action="store_true",
        help="Hiển thị danh sách nhân viên đã đăng ký",
    )
    action_group.add_argument(
        "--delete",
        action="store_true",
        help="Xóa dữ liệu sinh trắc học của nhân viên (cần --id)",
    )

    action_group.add_argument(
        "--check-duplicates",
        action="store_true",
        help="Tìm các mã nhân viên khác nhau nhưng cùng một khuôn mặt",
    )

    parser.add_argument("--id", type=str, help="Mã nhân viên (vd: EMP001)")
    parser.add_argument("--name", type=str, help='Tên đầy đủ (vd: "Nguyễn Văn A")')
    parser.add_argument("--folder", type=str, help="Đường dẫn thư mục ảnh (mode=folder)")
    parser.add_argument("--root", type=str, help="Thư mục gốc (mode=batch)")
    parser.add_argument(
        "--samples",
        type=int,
        default=5,
        help="Số ảnh cần chụp (mode=camera, số nguyên dương, mặc định=5)",
    )
    parser.add_argument(
        "--save-images",
        action="store_true",
        default=None,
        help="Lưu ảnh khuôn mặt thô vào data/employees/<ID> (mặc định: tắt)",
    )

    return parser.parse_args(argv)


def validate_cli_args(args) -> Tuple[bool, str]:
    """
    Kiểm tra và chuẩn hóa toàn bộ tham số CLI TRƯỚC KHI khởi tạo model hoặc mở Qdrant.
    Cập nhật trực tiếp `args.id` và `args.name` đã chuẩn hóa khi hợp lệ.
    """
    if args.list or getattr(args, "check_duplicates", False):
        return True, ""

    if args.delete:
        if not args.id:
            return False, "Cần cung cấp --id để xóa nhân viên."
        ok, err = validate_employee_id(args.id)
        if not ok:
            return False, err
        args.id = normalize_employee_id(args.id)
        return True, ""

    if args.mode in ("folder", "camera"):
        if not args.id or not args.name:
            return False, f"Chế độ {args.mode} cần cung cấp đầy đủ --id và --name."

        ok_id, err_id = validate_employee_id(args.id)
        if not ok_id:
            return False, err_id
        args.id = normalize_employee_id(args.id)

        ok_name, err_name = validate_full_name(args.name)
        if not ok_name:
            return False, err_name
        args.name = args.name.strip()

        if args.mode == "folder":
            if not args.folder:
                return False, "Chế độ folder cần cung cấp --folder."
            if not Path(args.folder).is_dir():
                return False, f"Thư mục ảnh không tồn tại: {args.folder}"
        else:
            ok_cnt, err_cnt = validate_sample_count(args.samples)
            if not ok_cnt:
                return False, err_cnt

        return True, ""

    if args.mode == "batch":
        if not args.root:
            args.root = str(Path(config.DATA_DIR) / "employees")
        if not Path(args.root).is_dir():
            return False, f"Thư mục gốc batch không tồn tại: {args.root}"
        return True, ""

    return False, "Cần cung cấp một chế độ hợp lệ (--mode, --list, hoặc --delete)."


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    ok, err = validate_cli_args(args)
    if not ok:
        logger.error(err)
        _write_register_error(err)
        sys.exit(1)

    pipeline = FaceRecognitionPipeline()
    should_close = not getattr(pipeline, "_initialized", False)
    try:
        pipeline.initialize()

        if args.list:
            list_employees(pipeline)
            return

        if args.check_duplicates:
            check_duplicates(pipeline)
            return

        if args.delete:
            delete_employee(pipeline, args.id)
            return

        allow_existing = False
        replace_existing = False

        if args.mode in ("folder", "camera") and args.id:
            while True:
                existing = pipeline.store.get_employee_points(args.id)
                if not existing:
                    break
                emp_name = existing[0].get("full_name", "")
                logger.warning(
                    f"Mã '{args.id}' đã tồn tại: {emp_name} "
                    f"({len(existing)} mẫu). Chọn hành động:"
                )
                print("  [1] Nhập mã khác")
                print("  [2] Thêm mẫu vào nhân viên này")
                print("  [3] Xóa dữ liệu cũ và đăng ký lại (chỉ xóa sau khi đăng ký mới thành công)")
                print("  [4] Hủy")
                choice = input("Lựa chọn (1/2/3/4): ").strip()

                if choice == "1":
                    new_raw_id = input("Nhập mã nhân viên mới: ").strip()
                    ok_new, err_new = validate_employee_id(new_raw_id)
                    if not ok_new:
                        logger.error(err_new)
                        continue
                    args.id = normalize_employee_id(new_raw_id)
                elif choice == "2":
                    logger.info(f"Sẽ thêm mẫu mới vào '{args.id}' ({emp_name})")
                    args.name = emp_name
                    allow_existing = True
                    break
                elif choice == "3":
                    confirm = input(
                        f"Xác nhận xóa '{args.id}' ({emp_name}) và đăng ký lại? (yes/no): "
                    ).strip().lower()
                    if confirm != "yes":
                        logger.info("Đã hủy đăng ký lại")
                        sys.exit(0)
                    replace_existing = True
                    break
                elif choice == "4":
                    logger.info("Hủy đăng ký")
                    sys.exit(0)
                else:
                    print("Lựa chọn không hợp lệ, thử lại.")

        if args.mode == "folder":
            register_from_folder(
                pipeline,
                args.id,
                args.name,
                args.folder,
                allow_existing=allow_existing,
                replace_existing=replace_existing,
            )

        elif args.mode == "camera":
            save_images = (
                bool(args.save_images)
                if args.save_images is not None
                else bool(config.SAVE_ENROLLMENT_IMAGES)
            )
            register_from_camera(
                pipeline,
                args.id,
                args.name,
                num_samples=args.samples,
                save_images=save_images,
                allow_existing=allow_existing,
                replace_existing=replace_existing,
            )

        elif args.mode == "batch":
            register_batch(pipeline, args.root)

        stats = pipeline.get_stats()
        logger.info(
            f"Hệ thống: {stats['total_employees']} nhân viên | "
            f"{stats['total_vectors']} vectors"
        )
    finally:
        if should_close:
            pipeline.close()


if __name__ == "__main__":
    main()
