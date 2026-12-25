"""
Module pipeline tổng hợp — kết nối SCRFD + ArcFace + Qdrant.

Đây là điểm vào duy nhất cho toàn bộ luồng nhận diện.
Các module bên ngoài (API, camera, script) chỉ cần dùng class này,
không cần biết chi tiết từng bước bên trong.

Luồng xử lý một frame:
  1. FaceDetector (SCRFD)    → phát hiện bbox + landmarks
  2. FaceRecognizer (ArcFace) → căn chỉnh + trích xuất embedding 512 chiều
  3. VectorStore (Qdrant)     → tìm kiếm nearest neighbor
  4. Pipeline                 → tổng hợp kết quả, trả về RecognitionResult
"""

import shutil
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import cv2
from loguru import logger

from core.config import config
from core.face_detector import FaceDetector, DetectedFace
from core.face_recognizer import FaceRecognizer, FaceEmbedding
from core.vector_store import VectorStore, SearchResult, acquire_registration_lock
from core.validation import (
    normalize_employee_id,
    validate_employee_id,
    validate_full_name,
    validate_sample_count,
)


def delete_employee_images(employee_id: str, data_dir: Optional[str] = None) -> bool:
    """
    Xóa thư mục ảnh sinh trắc học thô `data/employees/<employee_id>` một cách an toàn.
    Kiểm tra chặt chẽ định dạng mã nhân viên và phạm vi thư mục cha để ngăn path traversal.
    Trả về True nếu đã xóa thư mục tồn tại, False nếu không có thư mục ảnh nào.
    """
    ok, err = validate_employee_id(employee_id)
    if not ok:
        raise ValueError(err)

    norm_id = normalize_employee_id(employee_id)
    employees_root = (Path(data_dir or config.DATA_DIR) / "employees").resolve()
    if not employees_root.exists() or not employees_root.is_dir():
        return False

    removed = False
    for entry in list(employees_root.iterdir()):
        if not entry.is_dir() or entry.is_symlink():
            continue
        resolved = entry.resolve()
        if resolved.parent != employees_root or resolved == employees_root:
            continue
        if normalize_employee_id(entry.name) == norm_id:
            shutil.rmtree(resolved)
            logger.info(f"Đã xóa thư mục ảnh thô của nhân viên {norm_id}: {resolved}")
            removed = True
    return removed


# ------------------------------------------------------------------
# Enum và Dataclass kết quả
# ------------------------------------------------------------------

class RecognitionStatus(Enum):
    """Trạng thái nhận diện của một khuôn mặt."""
    RECOGNIZED   = "recognized"    # nhận diện thành công
    UNKNOWN      = "unknown"       # không tìm thấy trong database
    LOW_QUALITY  = "low_quality"   # ảnh khuôn mặt quá tối/mờ/nhỏ
    AMBIGUOUS    = "ambiguous"     # có nhiều ứng viên, không đủ chắc chắn
    ERROR        = "error"         # lỗi kỹ thuật


@dataclass
class RecognitionResult:
    """Kết quả nhận diện cho một khuôn mặt trong frame."""

    status: RecognitionStatus
    detected_face: DetectedFace          # thông tin từ SCRFD
    embedding: Optional[np.ndarray]      # vector 512 chiều (None nếu lỗi)
    match: Optional[SearchResult]        # kết quả khớp từ Qdrant (None nếu Unknown)
    processing_time_ms: float            # thời gian xử lý (ms)
    aligned_face: Optional[np.ndarray] = field(default=None)  # ảnh 112x112

    # --- Shortcut properties ---

    @property
    def employee_id(self) -> Optional[str]:
        return self.match.employee_id if self.match else None

    @property
    def full_name(self) -> Optional[str]:
        return self.match.full_name if self.match else None

    @property
    def similarity(self) -> float:
        return self.match.similarity if self.match else 0.0

    @property
    def is_recognized(self) -> bool:
        return self.status == RecognitionStatus.RECOGNIZED

    @property
    def display_label(self) -> str:
        """Nhãn hiển thị lên màn hình camera."""
        if self.status == RecognitionStatus.RECOGNIZED:
            return f"{self.full_name} ({self.similarity:.2f})"
        elif self.status == RecognitionStatus.UNKNOWN:
            return "Unknown"
        elif self.status == RecognitionStatus.LOW_QUALITY:
            return "Low Quality"
        elif self.status == RecognitionStatus.AMBIGUOUS:
            return "Ambiguous"
        return "Error"

    @property
    def label_color(self) -> Tuple[int, int, int]:
        """Màu BGR để vẽ lên frame."""
        colors = {
            RecognitionStatus.RECOGNIZED:  (0, 255, 0),    # xanh lá
            RecognitionStatus.UNKNOWN:     (0, 0, 255),    # đỏ
            RecognitionStatus.LOW_QUALITY: (0, 165, 255),  # cam
            RecognitionStatus.AMBIGUOUS:   (0, 255, 255),  # vàng
            RecognitionStatus.ERROR:       (128, 128, 128) # xám
        }
        return colors.get(self.status, (128, 128, 128))


@dataclass
class FrameResult:
    """Kết quả xử lý toàn bộ một frame từ camera."""

    results: List[RecognitionResult]    # danh sách kết quả, mỗi khuôn mặt một item
    frame_time_ms: float                # tổng thời gian xử lý frame
    face_count: int                     # số khuôn mặt phát hiện được

    @property
    def recognized_count(self) -> int:
        return sum(1 for r in self.results if r.is_recognized)

    @property
    def recognized_employees(self) -> List[str]:
        return [r.employee_id for r in self.results if r.is_recognized]


# ------------------------------------------------------------------
# Pipeline chính
# ------------------------------------------------------------------

class FaceRecognitionPipeline:
    """
    Pipeline tổng hợp SCRFD + ArcFace + Qdrant.

    Sử dụng:
        pipeline = FaceRecognitionPipeline()
        pipeline.initialize()

        # Nhận diện từ ảnh file
        results = pipeline.process_image("photo.jpg")

        # Nhận diện từ frame camera
        frame_result = pipeline.process_frame(frame)

        # Đăng ký nhân viên mới
        pipeline.register_employee("EMP001", "Nguyen Van A", images)
    """

    # Ngưỡng chất lượng khuôn mặt tối thiểu (dùng chung cho nhận diện và đăng ký)
    MIN_FACE_SCORE = config.ENROLL_MIN_FACE_SCORE
    MIN_FACE_SIZE  = 60       # pixel, bỏ qua khuôn mặt quá nhỏ

    def __init__(self):
        self.detector   = FaceDetector()
        self.recognizer = FaceRecognizer()
        self.store      = VectorStore()
        self._initialized = False

    def initialize(self) -> None:
        """
        Khởi tạo tất cả các module.
        Gọi một lần trước khi dùng pipeline.
        """
        if self._initialized:
            return

        logger.info("Khởi tạo pipeline nhận diện khuôn mặt...")
        t0 = time.time()

        self.detector.initialize()
        self.recognizer.initialize()
        self.store.initialize()

        elapsed = (time.time() - t0) * 1000
        self._initialized = True

        logger.success(
            f"Pipeline sẵn sàng | "
            f"model={config.INSIGHTFACE_MODEL} | "
            f"threshold={config.SIMILARITY_THRESHOLD} | "
            f"khởi tạo trong {elapsed:.0f}ms"
        )

    # ------------------------------------------------------------------
    # XỬ LÝ NHẬN DIỆN
    # ------------------------------------------------------------------

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        """
        Xử lý một frame từ camera: detect → embed → search.

        Args:
            frame: Ảnh BGR từ OpenCV (cv2.VideoCapture.read()).

        Returns:
            FrameResult chứa danh sách RecognitionResult cho mỗi khuôn mặt.
        """
        if not self._initialized:
            self.initialize()

        t_frame_start = time.time()

        # Bước 1: Phát hiện khuôn mặt bằng SCRFD
        faces = self.detector.detect(frame, min_face_size=self.MIN_FACE_SIZE)

        results = []
        for face in faces:
            try:
                result = self._process_single_face(frame, face)
            except Exception as exc:
                logger.error(f"Lỗi xử lý khuôn mặt đơn lẻ: {exc}")
                result = RecognitionResult(
                    status=RecognitionStatus.ERROR,
                    detected_face=face,
                    embedding=None,
                    match=None,
                    processing_time_ms=0.0,
                )
            results.append(result)

        frame_time = (time.time() - t_frame_start) * 1000

        return FrameResult(
            results=results,
            frame_time_ms=frame_time,
            face_count=len(faces),
        )

    def _process_single_face(
        self,
        frame: np.ndarray,
        face: DetectedFace,
    ) -> RecognitionResult:
        """Xử lý nhận diện cho một khuôn mặt đã phát hiện."""

        t_start = time.time()

        # Kiểm tra chất lượng: bỏ qua khuôn mặt detection score thấp
        if face.score < self.MIN_FACE_SCORE:
            return RecognitionResult(
                status=RecognitionStatus.LOW_QUALITY,
                detected_face=face,
                embedding=None,
                match=None,
                processing_time_ms=(time.time() - t_start) * 1000,
            )

        # Bước 2: Trích xuất embedding bằng ArcFace
        face_embedding: Optional[FaceEmbedding] = \
            self.recognizer.extract_embedding(frame, face)

        if face_embedding is None:
            return RecognitionResult(
                status=RecognitionStatus.ERROR,
                detected_face=face,
                embedding=None,
                match=None,
                processing_time_ms=(time.time() - t_start) * 1000,
            )

        # Bước 3: Tìm kiếm trong Qdrant (trả về cả kết quả lẫn trạng thái trong một truy vấn)
        match, status_str = self.store.match_with_status(face_embedding.embedding)
        status = {
            "recognized": RecognitionStatus.RECOGNIZED,
            "ambiguous": RecognitionStatus.AMBIGUOUS,
        }.get(status_str, RecognitionStatus.UNKNOWN)

        processing_time = (time.time() - t_start) * 1000

        sim_str = f"{match.similarity:.3f}" if match else "0.000"
        logger.debug(
            f"Face | status={status.value} | "
            f"{'→ ' + match.employee_id if match else 'Unknown'} | "
            f"sim={sim_str} | "
            f"{processing_time:.1f}ms"
        )

        return RecognitionResult(
            status=status,
            detected_face=face,
            embedding=face_embedding.embedding,
            match=match,
            processing_time_ms=processing_time,
            aligned_face=face_embedding.aligned_face,
        )

    def process_image(self, image_path: str) -> List[RecognitionResult]:
        """
        Nhận diện từ file ảnh tĩnh.

        Returns:
            Danh sách kết quả nhận diện cho từng khuôn mặt trong ảnh.
        """
        frame = FaceDetector.preprocess_image(image_path)
        if frame is None:
            return []

        result = self.process_frame(frame)
        return result.results

    # ------------------------------------------------------------------
    # ĐĂNG KÝ NHÂN VIÊN
    # ------------------------------------------------------------------

    def _employee_exists_safe(self, employee_id: str) -> bool:
        """Kiểm tra trùng mã nhân viên bao gồm cả các bản ghi legacy chưa chuẩn hóa hoa/thường."""
        try:
            return self.store.employee_exists(employee_id, include_unnormalized=True)
        except TypeError:
            return self.store.employee_exists(employee_id)

    def register_employee(
        self,
        employee_id: str,
        full_name: str,
        images: List[np.ndarray],
        min_samples: int = 1,
        embeddings: Optional[List[np.ndarray]] = None,
        allow_existing: bool = False,
        replace_existing: bool = False,
    ) -> Tuple[bool, str]:
        """
        Đăng ký nhân viên vào hệ thống với cơ chế kiểm tra trùng lặp nguyên tử (atomic).

        Args:
            employee_id: Mã nhân viên duy nhất, ví dụ "EMP001".
            full_name: Tên đầy đủ.
            images: Danh sách ảnh BGR (tối thiểu 1, khuyến nghị 3–5).
            min_samples: Số mẫu hợp lệ tối thiểu để đăng ký thành công (>= 1).
            embeddings: Danh sách embedding đã trích xuất sẵn (nếu có).
            allow_existing: Cho phép nối thêm mẫu mới vào nhân viên đã tồn tại.
            replace_existing: Thay thế toàn bộ mẫu cũ chỉ sau khi mẫu mới đã lưu thành công.

        Returns:
            (success: bool, message: str)
        """
        if not self._initialized:
            self.initialize()

        if allow_existing and replace_existing:
            return False, "Không thể bật đồng thời allow_existing và replace_existing."

        ok, err = validate_employee_id(employee_id)
        if not ok:
            return False, err
        employee_id = normalize_employee_id(employee_id)

        full_name = (full_name or "").strip()
        ok, err = validate_full_name(full_name)
        if not ok:
            return False, err

        ok, err = validate_sample_count(min_samples)
        if not ok:
            return False, err

        # Kiểm tra nhanh trước khi trích xuất embedding tốn tài nguyên
        if not allow_existing and not replace_existing and self._employee_exists_safe(employee_id):
            return False, (
                f"Mã nhân viên '{employee_id}' đã tồn tại. "
                f"Hãy dùng mã khác, hoặc xóa/thêm mẫu qua scripts/register_employee.py."
            )

        if embeddings is not None:
            valid_embeddings = [e for e in embeddings if e is not None]
            failed_images = 0
        else:
            if not images:
                return False, "Không có ảnh nào được cung cấp"

            valid_embeddings = []
            failed_images = 0

            for i, img in enumerate(images):
                faces = self.detector.detect(img, min_face_size=self.MIN_FACE_SIZE)
                if len(faces) == 0:
                    logger.warning(f"Ảnh {i+1}: Không phát hiện khuôn mặt")
                    failed_images += 1
                    continue
                if len(faces) > 1:
                    logger.warning(
                        f"Ảnh {i+1}: Phát hiện {len(faces)} khuôn mặt — bỏ qua để tránh đăng ký nhầm người"
                    )
                    failed_images += 1
                    continue
                face = faces[0]

                if face.score < self.MIN_FACE_SCORE:
                    logger.warning(
                        f"Ảnh {i+1}: Khuôn mặt chất lượng thấp "
                        f"(score={face.score:.2f} < {self.MIN_FACE_SCORE})"
                    )
                    failed_images += 1
                    continue

                fe = self.recognizer.extract_embedding(img, face)
                if fe is None:
                    failed_images += 1
                    continue

                valid_embeddings.append(fe.embedding)
                logger.debug(f"Ảnh {i+1}: Trích xuất embedding thành công")

        if len(valid_embeddings) < min_samples:
            total_in = len(embeddings) if embeddings is not None else len(images)
            msg = (
                f"Chỉ trích xuất được {len(valid_embeddings)}/{total_in} embedding "
                f"(cần đủ {min_samples}). "
                f"Hủy đăng ký, vui lòng thực hiện lại từ đầu."
            )
            return False, msg

        # Kiểm tra trùng ID, nhất quán metadata, ghi mới, xóa cũ (nếu replace_existing) và hậu kiểm
        rollback_incomplete = False
        mutation_indeterminate = False
        try:
            with acquire_registration_lock():
                exists_now = self._employee_exists_safe(employee_id)
                if exists_now and not allow_existing and not replace_existing:
                    return False, (
                        f"Mã nhân viên '{employee_id}' đã tồn tại. "
                        f"Hãy dùng mã khác, hoặc xóa/thêm mẫu qua scripts/register_employee.py."
                    )

                old_point_ids: List[str] = []
                start_index = 0
                employee_uuid: Optional[str] = None

                if exists_now and (replace_existing or allow_existing):
                    existing_points = self.store.get_employee_points(employee_id)
                    if existing_points:
                        present_uuids = {
                            p.get("employee_uuid")
                            for p in existing_points
                            if p.get("employee_uuid")
                        }
                        missing_uuid = any(not p.get("employee_uuid") for p in existing_points)
                        if len(present_uuids) > 1 or (present_uuids and missing_uuid):
                            return False, (
                                f"Dữ liệu employee_uuid của '{employee_id}' không đồng nhất "
                                f"({sorted(present_uuids)}). Từ chối ghi để bảo vệ toàn vẹn dữ liệu."
                            )
                        if allow_existing and missing_uuid and not present_uuids:
                            return False, (
                                f"Nhân viên '{employee_id}' là dữ liệu legacy chưa có employee_uuid. "
                                f"Cần migration trước khi thêm mẫu để tránh trộn UUID."
                            )
                        if allow_existing:
                            existing_names = {
                                (p.get("full_name") or "").strip()
                                for p in existing_points
                                if p.get("full_name") is not None
                            }
                            if len(existing_names) > 1:
                                return False, (
                                    f"Dữ liệu full_name của '{employee_id}' không đồng nhất "
                                    f"({sorted(existing_names)}). Từ chối thêm mẫu."
                                )
                            if existing_names and full_name not in existing_names:
                                return False, (
                                    f"Tên '{full_name}' không khớp với tên hiện tại "
                                    f"({sorted(existing_names)}) của mã '{employee_id}'."
                                )
                        employee_uuid = next(iter(present_uuids)) if present_uuids else None

                    if replace_existing:
                        old_point_ids = [
                            p["point_id"] for p in existing_points if p.get("point_id")
                        ]
                    else:
                        start_index = len(existing_points)

                if hasattr(self.store, "find_duplicate_identity"):
                    for emb in valid_embeddings:
                        dup_match = self.store.find_duplicate_identity(
                            emb,
                            exclude_employee_id=employee_id,
                        )
                        if isinstance(dup_match, SearchResult):
                            dup_id = normalize_employee_id(dup_match.employee_id)
                            return False, (
                                f"Khuôn mặt này đã được đăng ký cho nhân viên "
                                f"'{dup_match.full_name}' ({dup_id}) (similarity={dup_match.similarity:.2f}). "
                                f"Không thể đăng ký cùng một khuôn mặt dưới hai mã nhân viên."
                            )

                add_kwargs = {
                    "employee_id": employee_id,
                    "full_name": full_name,
                    "embeddings": valid_embeddings,
                    "start_index": start_index,
                }
                if isinstance(employee_uuid, str) and employee_uuid:
                    add_kwargs["extra_payload"] = {"employee_uuid": employee_uuid}

                point_ids = self.store.add_multiple_embeddings(**add_kwargs)

                if replace_existing:
                    try:
                        if old_point_ids:
                            mutation_indeterminate = True
                            if hasattr(self.store, "delete_points"):
                                self.store.delete_points(old_point_ids)
                            else:
                                for pid in old_point_ids:
                                    self.store.delete_point(pid)

                        # Hậu kiểm sau thay thế: không còn point cũ và tổng số vector khớp đúng số mẫu mới
                        remaining_points = self.store.get_employee_points(employee_id)
                        remaining_ids = {
                            p["point_id"] for p in remaining_points if p.get("point_id")
                        }
                        leftover_old = remaining_ids.intersection(old_point_ids)
                        expected_count = len(point_ids)

                        if leftover_old or len(remaining_points) != expected_count or len(remaining_points) < min_samples:
                            raise RuntimeError(
                                f"Hậu kiểm sau thay thế thất bại cho '{employee_id}': "
                                f"còn {len(remaining_points)} vector (kỳ vọng {expected_count}, tối thiểu {min_samples}), "
                                f"point cũ còn sót={sorted(leftover_old)}"
                            )
                        mutation_indeterminate = False
                    except Exception as replace_exc:
                        logger.error(
                            f"Lỗi ở bước xóa/hậu kiểm vector cũ của '{employee_id}': {replace_exc}. "
                            f"Đang hoàn tác {len(point_ids)} vector mới..."
                        )
                        rollback_failures = []
                        for pid in point_ids:
                            try:
                                if hasattr(self.store, "delete_point"):
                                    self.store.delete_point(pid)
                            except Exception as rb_exc:
                                rollback_failures.append((pid, rb_exc))
                        if rollback_failures:
                            rollback_incomplete = True
                            logger.critical(
                                f"KHÔNG THỂ HOÀN TÁC HẾT vector mới cho '{employee_id}'! "
                                f"Cần kiểm tra thủ công các point: {rollback_failures}"
                            )
                        raise
        except Exception as exc:
            if rollback_incomplete or mutation_indeterminate:
                msg = (
                    f"CẢNH BÁO TRẠNG THÁI KHÔNG XÁC ĐỊNH / HOÀN TÁC CHƯA HOÀN TẤT "
                    f"cho '{employee_id}' ({exc}). Cần kiểm tra lại dữ liệu Qdrant ngay."
                )
            else:
                msg = f"Lỗi lưu dữ liệu vào Qdrant ({exc}). Đã hủy đăng ký, vui lòng thử lại từ đầu."
            logger.error(msg)
            return False, msg

        msg = (
            f"Đăng ký thành công nhân viên {full_name} ({employee_id}): "
            f"{len(point_ids)} mẫu được lưu"
            + (f", {failed_images} ảnh bị bỏ qua" if failed_images else "")
        )
        logger.success(msg)
        return True, msg

    def register_from_folder(
        self,
        employee_id: str,
        full_name: str,
        folder_path: str,
        allow_existing: bool = False,
        replace_existing: bool = False,
    ) -> Tuple[bool, str]:
        """
        Đăng ký nhân viên từ thư mục chứa ảnh.
        Tự động đọc tất cả file .jpg, .jpeg, .png, .bmp, .webp trong thư mục.
        """
        folder = Path(folder_path)
        if not folder.exists():
            return False, f"Thư mục không tồn tại: {folder_path}"

        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        image_paths = [
            p for p in folder.iterdir()
            if p.suffix.lower() in image_exts
        ]

        if not image_paths:
            return False, f"Không tìm thấy ảnh trong thư mục: {folder_path}"

        images = []
        for p in sorted(image_paths):
            img = cv2.imread(str(p))
            if img is not None:
                images.append(img)

        logger.info(
            f"Đăng ký {full_name} ({employee_id}) "
            f"từ {len(images)} ảnh trong {folder_path}"
        )

        return self.register_employee(
            employee_id,
            full_name,
            images,
            allow_existing=allow_existing,
            replace_existing=replace_existing,
        )

    def delete_employee_data(
        self,
        employee_id: str,
        data_dir: Optional[str] = None,
    ) -> Tuple[int, bool]:
        """
        Xóa dữ liệu sinh trắc học của nhân viên (vector Qdrant + thư mục ảnh thô),
        nhưng giữ nguyên lịch sử chấm công trong SQLite.

        Returns:
            (deleted_vector_count, deleted_image_dir)
        """
        if not self._initialized:
            self.initialize()

        ok, err = validate_employee_id(employee_id)
        if not ok:
            raise ValueError(err)
        norm_id = normalize_employee_id(employee_id)

        with acquire_registration_lock():
            deleted_vectors = self.store.delete_employee(norm_id)
            deleted_imgs = delete_employee_images(norm_id, data_dir=data_dir)
        return deleted_vectors, deleted_imgs

    # ------------------------------------------------------------------
    # HIỂN THỊ KẾT QUẢ
    # ------------------------------------------------------------------

    def draw_results(
        self,
        frame: np.ndarray,
        frame_result: FrameResult,
        show_similarity: bool = True,
        show_fps: bool = True,
    ) -> np.ndarray:
        """
        Vẽ kết quả nhận diện lên frame để hiển thị.

        Args:
            frame: Frame gốc từ camera.
            frame_result: Kết quả từ process_frame().
            show_similarity: Hiển thị similarity score.
            show_fps: Hiển thị FPS ước tính.

        Returns:
            Frame đã vẽ annotation.
        """
        output = frame.copy()
        from core.font_utils import put_text_vi, put_text_box_vi, measure_text

        for res in frame_result.results:
            x1, y1, x2, y2 = res.detected_face.bbox
            color = res.label_color

            # Bounding box
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

            # Nhãn tên + similarity — dùng Pillow để hỗ trợ tiếng Việt
            if show_similarity and res.is_recognized:
                label = f"{res.full_name}  {res.similarity:.2f}"
            else:
                label = res.display_label

            tw, th = measure_text(label, size=20)
            # Nền cho text
            cv2.rectangle(
                output,
                (x1, y1 - th - 12),
                (x1 + tw + 10, y1),
                color, -1,
            )
            put_text_vi(output, label, (x1 + 4, y1 - th - 8), size=20, color=(0, 0, 0))

        # Thông tin tổng quan góc trên trái
        info_lines = [
            f"Faces: {frame_result.face_count}",
            f"Recognized: {frame_result.recognized_count}",
        ]
        if show_fps and frame_result.frame_time_ms > 0:
            fps = 1000 / frame_result.frame_time_ms
            info_lines.append(f"FPS: {fps:.1f}")

        for i, line in enumerate(info_lines):
            cv2.putText(
                output, line,
                (10, 25 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
            )

        return output

    # ------------------------------------------------------------------
    # TIỆN ÍCH
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        """Thông tin tổng quan về trạng thái hệ thống."""
        employees = self.store.get_all_employees()
        return {
            "total_employees": len(employees),
            "total_vectors": self.store.count(),
            "model": config.INSIGHTFACE_MODEL,
            "threshold": config.SIMILARITY_THRESHOLD,
            "collection": config.QDRANT_COLLECTION,
            "employees": employees,
        }

    def __repr__(self) -> str:
        status = "ready" if self._initialized else "not initialized"
        return (
            f"FaceRecognitionPipeline("
            f"model={config.INSIGHTFACE_MODEL}, "
            f"threshold={config.SIMILARITY_THRESHOLD}, "
            f"status={status})"
        )
