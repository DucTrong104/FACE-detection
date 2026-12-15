"""
Script đăng ký nhân viên vào hệ thống nhận diện khuôn mặt.

Có 3 chế độ đăng ký:
  1. Từ thư mục ảnh sẵn có
  2. Chụp trực tiếp từ camera
  3. Hàng loạt từ cấu trúc thư mục chuẩn

Cách dùng:
  # Chế độ 1: Từ thư mục ảnh
  python scripts/register_employee.py --mode folder --id EMP001 --name "Nguyen Van A" --folder data/employees/EMP001

  # Chế độ 2: Chụp từ camera
  python scripts/register_employee.py --mode camera --id EMP001 --name "Nguyen Van A" --samples 5

  # Chế độ 3: Hàng loạt (cấu trúc: data/employees/<employee_id>/<name>/)
  python scripts/register_employee.py --mode batch --root data/employees

  # Xem danh sách đã đăng ký
  python scripts/register_employee.py --list

  # Xóa nhân viên
  python scripts/register_employee.py --delete --id EMP001
"""

import sys
import os
import argparse
import time

# Thêm thư mục gốc vào sys.path để import core.*
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
from pathlib import Path
from loguru import logger
from tqdm import tqdm

from core.config import config
from core.pipeline import FaceRecognitionPipeline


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
    # [FIX] "../logs" phụ thuộc CWD → khi chạy từ thư mục gốc, log bị ghi RA NGOÀI
    # dự án. Dùng config.LOGS_DIR (neo theo thư mục gốc) để luôn đúng chỗ.
    str(Path(config.LOGS_DIR) / "register_{time:YYYY-MM-DD}.log"),
    rotation="1 day",
    retention="7 days",
    level="DEBUG",
)


# ------------------------------------------------------------------
# Chế độ 1: Đăng ký từ thư mục ảnh
# ------------------------------------------------------------------

def register_from_folder(
    pipeline: FaceRecognitionPipeline,
    employee_id: str,
    full_name: str,
    folder_path: str,
    allow_existing: bool = False,
) -> None:
    """Đăng ký nhân viên từ thư mục chứa ảnh."""
    logger.info(f"Đăng ký từ thư mục: {folder_path}")

    success, message = pipeline.register_from_folder(
        employee_id=employee_id,
        full_name=full_name,
        folder_path=folder_path,
        allow_existing=allow_existing,
    )

    if success:
        logger.success(message)
    else:
        logger.error(message)
        sys.exit(1)


# ------------------------------------------------------------------
# Chế độ 2: Chụp từ camera
# ------------------------------------------------------------------

def register_from_camera(
    pipeline: FaceRecognitionPipeline,
    employee_id: str,
    full_name: str,
    num_samples: int = 5,
    save_images: bool = True,
    allow_existing: bool = False,
) -> None:
    """
    Chụp ảnh khuôn mặt trực tiếp từ camera và đăng ký.

    Hướng dẫn:
      - Nhấn SPACE để chụp ảnh (cần phát hiện được khuôn mặt)
      - Nhấn Q hoặc ESC để hủy
    """
    from core.config import config

    cap = cv2.VideoCapture(config.CAMERA_SOURCE)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        logger.error(f"Không mở được camera: {config.CAMERA_SOURCE}")
        sys.exit(1)

    # Thư mục lưu ảnh đã chụp
    save_dir = None
    if save_images:
        # [FIX] "../data/employees" ghi ảnh ra ngoài dự án khi chạy từ thư mục gốc
        # (đúng như hướng dẫn ở đầu file). Dùng config.DATA_DIR neo theo thư mục gốc.
        save_dir = Path(config.DATA_DIR) / "employees" / employee_id
        save_dir.mkdir(parents=True, exist_ok=True)

    captured_images = []
    captured_embeddings = []
    font = cv2.FONT_HERSHEY_SIMPLEX

    logger.info(
        f"Camera đang mở | "
        f"Nhân viên: {full_name} ({employee_id}) | "
        f"Cần chụp: {num_samples} ảnh"
    )
    logger.info("Nhấn SPACE để chụp | Q/ESC để hủy")

    while len(captured_images) < num_samples:
        ret, frame = cap.read()
        if not ret:
            logger.error("Không đọc được frame từ camera")
            break

        display = frame.copy()
        remaining = num_samples - len(captured_images)

        # Phát hiện khuôn mặt để hiển thị hướng dẫn
        faces = pipeline.detector.detect(frame)

        if len(faces) > 1:
            # [ADD] Cảnh báo trực quan khi có >1 người: vẽ tất cả mặt màu đỏ để
            # người dùng biết vì sao chưa chụp được (tránh đăng ký nhầm người bên cạnh).
            for f in faces:
                fx1, fy1, fx2, fy2 = f.bbox
                cv2.rectangle(display, (fx1, fy1), (fx2, fy2), (0, 0, 255), 2)
            cv2.putText(display, f"Phat hien {len(faces)} khuon mat - chi 1 nguoi!",
                        (10, frame.shape[0] - 15),
                        font, 0.6, (0, 0, 255), 1, cv2.LINE_AA)
        elif faces:
            # Vẽ bounding box khuôn mặt duy nhất
            face = faces[0]
            x1, y1, x2, y2 = face.bbox
            color = (0, 255, 0) if face.score >= 0.7 else (0, 165, 255)
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

            # Chất lượng
            quality_text = f"Score: {face.score:.2f}"
            cv2.putText(display, quality_text, (x1, y2 + 20),
                        font, 0.5, color, 1, cv2.LINE_AA)

            # Hướng dẫn chụp
            guide = "SPACE: Chup anh" if face.score >= 0.6 else "Di chuyen vao giua!"
            cv2.putText(display, guide, (10, frame.shape[0] - 15),
                        font, 0.6, (255, 255, 0), 1, cv2.LINE_AA)
        else:
            # Không thấy khuôn mặt
            cv2.putText(display, "Khong phat hien khuon mat!",
                        (10, frame.shape[0] - 15),
                        font, 0.6, (0, 0, 255), 1, cv2.LINE_AA)

        # Thông tin trạng thái góc trên
        cv2.putText(display, f"Nhan vien: {full_name} ({employee_id})",
                    (10, 25), font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(display, f"Da chup: {len(captured_images)}/{num_samples}",
                    (10, 50), font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(display, f"Con lai: {remaining} anh",
                    (10, 75), font, 0.6, (0, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow(f"Dang ky: {full_name}", display)

        key = cv2.waitKey(1) & 0xFF

        # Nhấn SPACE để chụp
        if key == ord(" "):
            if not faces:
                logger.warning("Không phát hiện khuôn mặt, chưa chụp được")
                continue

            # [FIX] Trước đây lấy faces[0] dù có nhiều người → người đứng gần
            # camera hơn có thể bị đăng ký nhầm. Giờ từ chối chụp khi ≠ 1 mặt.
            if len(faces) > 1:
                logger.warning(f"Phát hiện {len(faces)} khuôn mặt, chỉ để 1 người trong khung hình")
                continue

            face = faces[0]
            if face.score < 0.6:
                logger.warning(f"Chất lượng thấp (score={face.score:.2f}), hãy thử lại")
                continue

            # Trích xuất embedding ngay khi chụp — nếu lỗi thì không tính ảnh này
            fe = pipeline.recognizer.extract_embedding(frame, face)
            if fe is None:
                logger.warning("Không trích xuất được embedding từ ảnh này, vui lòng chụp lại")
                continue

            # Lưu frame và embedding hợp lệ đã trích xuất
            captured_images.append(frame.copy())
            captured_embeddings.append(fe.embedding)
            idx = len(captured_images)

            # Lưu ảnh ra file nếu cần
            if save_dir:
                img_path = save_dir / f"sample_{idx:02d}.jpg"
                cv2.imwrite(str(img_path), frame)

            # Flash xanh báo chụp thành công
            flash = frame.copy()
            cv2.rectangle(flash, (0, 0), (flash.shape[1], flash.shape[0]),
                          (0, 255, 0), 20)
            cv2.imshow(f"Dang ky: {full_name}", flash)
            cv2.waitKey(200)

            logger.info(f"Chụp ảnh {idx}/{num_samples} thành công")

        # Nhấn Q hoặc ESC để hủy
        elif key in [ord("q"), ord("Q"), 27]:
            logger.warning("Hủy đăng ký")
            cap.release()
            cv2.destroyAllWindows()
            sys.exit(0)

    cap.release()
    cv2.destroyAllWindows()

    if len(captured_embeddings) < num_samples:
        logger.error(
            f"Chỉ thu thập được {len(captured_embeddings)}/{num_samples} ảnh hợp lệ. "
            "Hủy đăng ký, vui lòng bắt đầu lại từ đầu."
        )
        sys.exit(1)

    # Đăng ký all-or-nothing dùng đúng các embedding đã trích xuất khi chụp (không trích xuất lại)
    logger.info(f"Đang đăng ký {len(captured_embeddings)}/{num_samples} mẫu embedding...")
    success, message = pipeline.register_employee(
        employee_id=employee_id,
        full_name=full_name,
        images=captured_images,
        min_samples=num_samples,
        embeddings=captured_embeddings,
        allow_existing=allow_existing,
    )

    if success:
        logger.success(message)
    else:
        logger.error(message)
        sys.exit(1)


# ------------------------------------------------------------------
# Chế độ 3: Đăng ký hàng loạt
# ------------------------------------------------------------------

def register_batch(
    pipeline: FaceRecognitionPipeline,
    root_folder: str,
) -> None:
    """
    Đăng ký hàng loạt từ cấu trúc thư mục:

    data/employees/
    ├── EMP001_Nguyen_Van_A/
    │   ├── sample_01.jpg
    │   ├── sample_02.jpg
    │   └── ...
    ├── EMP002_Tran_Thi_B/
    │   └── ...

    Quy ước đặt tên thư mục: <employee_id>_<ten_nhan_vien>
    Dấu gạch dưới (_) thay cho dấu cách trong tên.
    """
    root = Path(root_folder)
    if not root.exists():
        logger.error(f"Thư mục không tồn tại: {root_folder}")
        sys.exit(1)

    subdirs = [d for d in root.iterdir() if d.is_dir()]
    if not subdirs:
        logger.error(f"Không tìm thấy thư mục con nào trong: {root_folder}")
        sys.exit(1)

    logger.info(f"Tìm thấy {len(subdirs)} thư mục nhân viên")

    success_count = 0
    fail_count = 0

    for subdir in tqdm(sorted(subdirs), desc="Đang đăng ký"):
        # Tách employee_id và tên từ tên thư mục
        parts = subdir.name.split("_", 1)
        if len(parts) < 2:
            logger.warning(
                f"Bỏ qua '{subdir.name}': "
                f"Tên thư mục không đúng định dạng <id>_<ten>"
            )
            fail_count += 1
            continue

        employee_id = parts[0]
        full_name = parts[1].replace("_", " ")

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
    """Xóa toàn bộ vector của một nhân viên."""
    # Kiểm tra tồn tại
    points = pipeline.store.get_employee_points(employee_id)
    if not points:
        logger.error(f"Không tìm thấy nhân viên: {employee_id}")
        sys.exit(1)

    full_name = points[0].get("full_name", "")
    logger.warning(
        f"Sắp xóa {len(points)} vector của "
        f"{full_name} ({employee_id})"
    )

    confirm = input("Xác nhận xóa? (yes/no): ").strip().lower()
    if confirm != "yes":
        logger.info("Hủy xóa")
        return

    deleted = pipeline.store.delete_employee(employee_id)
    logger.success(f"Đã xóa {deleted} vector của {employee_id}")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Đăng ký nhân viên vào hệ thống nhận diện khuôn mặt",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument(
        "--mode",
        choices=["folder", "camera", "batch"],
        help=(
            "Chế độ đăng ký:\n"
            "  folder  - từ thư mục ảnh sẵn có\n"
            "  camera  - chụp trực tiếp từ camera\n"
            "  batch   - hàng loạt từ cấu trúc thư mục chuẩn"
        ),
    )
    parser.add_argument("--id",     type=str, help="Mã nhân viên (vd: EMP001)")
    parser.add_argument("--name",   type=str, help='Tên đầy đủ (vd: "Nguyen Van A")')
    parser.add_argument("--folder", type=str, help="Đường dẫn thư mục ảnh (mode=folder)")
    parser.add_argument("--root",   type=str, help="Thư mục gốc (mode=batch)")
    parser.add_argument("--samples",type=int, default=5,
                        help="Số ảnh cần chụp (mode=camera, mặc định=5)")
    parser.add_argument("--list",   action="store_true",
                        help="Hiển thị danh sách nhân viên đã đăng ký")
    parser.add_argument("--delete", action="store_true",
                        help="Xóa nhân viên (cần --id)")

    return parser.parse_args()


def main():
    args = parse_args()

    # Khởi tạo pipeline
    pipeline = FaceRecognitionPipeline()
    pipeline.initialize()

    # --- Hiển thị danh sách ---
    if args.list:
        list_employees(pipeline)
        return

    # --- Xóa nhân viên ---
    if args.delete:
        if not args.id:
            logger.error("Cần cung cấp --id để xóa nhân viên")
            sys.exit(1)
        delete_employee(pipeline, args.id)
        return

    # --- Các chế độ đăng ký ---
    if not args.mode:
        logger.error("Cần cung cấp --mode (folder/camera/batch)")
        sys.exit(1)

    # Kiểm tra trùng mã nhân viên trước khi đăng ký
    # [ADD] Cờ cho biết người dùng chọn "Thêm mẫu" → truyền xuống pipeline,
    # vì pipeline giờ mặc định từ chối ID trùng.
    allow_existing = False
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
            print("  [3] Xóa và đăng ký lại")
            print("  [4] Hủy")
            choice = input("Lựa chọn (1/2/3/4): ").strip()

            if choice == "1":
                args.id = input("Nhập mã nhân viên mới: ").strip()
                if not args.id:
                    logger.error("Mã không được để trống")
                    sys.exit(1)
            elif choice == "2":
                logger.info(f"Sẽ thêm mẫu mới vào '{args.id}' ({emp_name})")
                args.name = emp_name  # giữ nguyên tên cũ
                allow_existing = True
                break
            elif choice == "3":
                pipeline.store.delete_employee(args.id)
                logger.info(f"Đã xóa dữ liệu cũ của '{args.id}'")
                break
            elif choice == "4":
                logger.info("Hủy đăng ký")
                sys.exit(0)
            else:
                print("Lựa chọn không hợp lệ, thử lại.")

    if args.mode == "folder":
        if not all([args.id, args.name, args.folder]):
            logger.error("Chế độ folder cần: --id, --name, --folder")
            sys.exit(1)
        register_from_folder(pipeline, args.id, args.name, args.folder, allow_existing)

    elif args.mode == "camera":
        if not all([args.id, args.name]):
            logger.error("Chế độ camera cần: --id, --name")
            sys.exit(1)
        register_from_camera(pipeline, args.id, args.name, args.samples,
                             allow_existing=allow_existing)

    elif args.mode == "batch":
        if not args.root:
            # [FIX] Thay "../data/employees" (phụ thuộc CWD) bằng đường dẫn tuyệt đối
            args.root = str(Path(config.DATA_DIR) / "employees")
        register_batch(pipeline, args.root)

    # In thống kê sau khi đăng ký
    stats = pipeline.get_stats()
    logger.info(
        f"Hệ thống: {stats['total_employees']} nhân viên | "
        f"{stats['total_vectors']} vectors"
    )


if __name__ == "__main__":
    main()
