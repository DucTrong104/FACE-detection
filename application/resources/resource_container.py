"""
Shared backend resource owner for single-process Admin + Kiosk deployment.

Ensures:
  - Exactly ONE Qdrant Local client (owned by `FaceRecognitionPipeline.store`).
  - Shared `FaceDetector`, `FaceRecognizer`, and `AttendanceDB`.
  - Exclusive `cv2.VideoCapture` lease so Kiosk and Enrollment never clash.
  - Deterministic startup and shutdown.
"""

import threading
from typing import Any, Callable, Optional

from loguru import logger

from core.attendance_db import AttendanceDB
from core.camera_settings import load_camera_mirrored
from core.config import config
from core.pipeline import FaceRecognitionPipeline


class ResourceContainer:
    """Single owner for all shared backend resources."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        pipeline_factory: Optional[Callable[[], FaceRecognitionPipeline]] = None,
        db_factory: Optional[Callable[[], AttendanceDB]] = None,
    ):
        self._lock = threading.RLock()
        self._qdrant_lock = threading.RLock()
        self._camera_lock = threading.Lock()

        self._db_path = db_path
        self._pipeline_factory = pipeline_factory or FaceRecognitionPipeline
        self._db_factory = db_factory or (
            (lambda: AttendanceDB(self._db_path)) if self._db_path else AttendanceDB
        )

        self._pipeline: Optional[FaceRecognitionPipeline] = None
        self._db: Optional[AttendanceDB] = None
        self._initialized: bool = False
        self._sync: Any = None

        self._camera: Any = None
        self._camera_owner: Optional[str] = None
        self.camera_mirrored: bool = load_camera_mirrored()

    @property
    def is_initialized(self) -> bool:
        with self._lock:
            return self._initialized

    @property
    def qdrant_lock(self) -> threading.RLock:
        """Lock serializing Qdrant Local operations across Admin and Kiosk threads."""
        return self._qdrant_lock

    @property
    def pipeline(self) -> FaceRecognitionPipeline:
        with self._lock:
            if not self._initialized or self._pipeline is None:
                raise RuntimeError("ResourceContainer chưa được khởi tạo.")
            return self._pipeline

    @property
    def db(self) -> AttendanceDB:
        with self._lock:
            if not self._initialized or self._db is None:
                raise RuntimeError("ResourceContainer chưa được khởi tạo.")
            return self._db

    @property
    def sync(self) -> Any:
        """SyncWorker khi bật đồng bộ trung tâm, ngược lại là None."""
        with self._lock:
            return self._sync

    @property
    def camera_owner(self) -> Optional[str]:
        with self._camera_lock:
            return self._camera_owner

    def initialize(self) -> None:
        """Khởi tạo toàn bộ tài nguyên dùng chung; dọn dẹp nếu lỗi giữa chừng."""
        with self._lock:
            if self._initialized:
                return
            pipeline = None
            try:
                db = self._db_factory()
                pipeline = self._pipeline_factory()
                pipeline.initialize()
                self._db = db
                self._pipeline = pipeline
                self._initialized = True
                if config.SYNC_ENABLED:
                    from application.workers.sync_worker import create_sync_worker

                    self._sync = create_sync_worker(db, pipeline.store)
                    self._sync.start()
                logger.info("ResourceContainer initialized successfully")
            except Exception:
                if pipeline is not None:
                    try:
                        pipeline.close()
                    except Exception as close_exc:
                        logger.warning(f"Cleanup after failed init raised: {close_exc}")
                self._pipeline = None
                self._db = None
                self._initialized = False
                raise

    def acquire_camera(self, owner: str, source: Any = None) -> Any:
        """Cấp quyền sử dụng độc quyền camera cho một owner (vd: 'kiosk' hoặc 'enrollment')."""
        import cv2

        with self._camera_lock:
            if self._camera is not None:
                raise RuntimeError(
                    f"Camera đang được sử dụng bởi '{self._camera_owner}', không thể cấp cho '{owner}'."
                )
            src = config.CAMERA_SOURCE if source is None else source
            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                try:
                    cap.release()
                except Exception:
                    pass
                raise RuntimeError(f"Không mở được camera: {src}")
            if isinstance(src, int):
                # Webcam mặc định mở 640x480; áp dụng độ phân giải đã cấu hình và giảm trễ buffer.
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._camera = cap
            self._camera_owner = owner
            return cap

    def release_camera(self, owner: Optional[str] = None) -> None:
        """Giải phóng camera an toàn."""
        with self._camera_lock:
            if self._camera is None:
                self._camera_owner = None
                return
            if owner is not None and self._camera_owner != owner:
                raise RuntimeError(
                    f"'{owner}' không sở hữu camera hiện tại ('{self._camera_owner}')."
                )
            try:
                self._camera.release()
            except Exception as exc:
                logger.warning(f"Lỗi khi giải phóng camera ({self._camera_owner}): {exc}")
            finally:
                self._camera = None
                self._camera_owner = None

    def shutdown(self) -> None:
        """Đóng toàn bộ tài nguyên theo thứ tự an toàn, không để rò rỉ handle khi có lỗi."""
        errors = []
        try:
            self.release_camera(owner=None)
        except Exception as exc:
            errors.append(exc)

        with self._lock:
            sync, self._sync = self._sync, None
        if sync is not None:
            # Ngoài _lock: luồng đồng bộ phải dừng trước khi đóng Qdrant
            sync.stop()

        with self._lock:
            if self._pipeline is not None:
                try:
                    self._pipeline.close()
                except Exception as exc:
                    errors.append(exc)
                finally:
                    self._pipeline = None
            self._db = None
            self._initialized = False

        if errors:
            logger.warning(f"ResourceContainer shutdown encountered errors: {errors}")
