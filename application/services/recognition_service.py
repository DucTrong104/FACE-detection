"""Face recognition orchestration service backed by shared ResourceContainer."""

import time
from typing import List, Optional

import numpy as np

from application.resources.resource_container import ResourceContainer
from application.services.models import ServiceResult
from core.pipeline import FrameResult, RecognitionResult, RecognitionStatus


class RecognitionService:
    """Điều phối nhận diện khuôn mặt dùng chung `FaceRecognitionPipeline`."""

    def __init__(self, resources: ResourceContainer):
        self._res = resources

    def recognize_frame(
        self,
        frame_bgr: np.ndarray,
        captured_at: Optional[float] = None,
    ) -> ServiceResult[FrameResult]:
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return ServiceResult.failure("INVALID_FRAME", "Frame đầu vào rỗng hoặc None.")
        ts = captured_at if captured_at is not None else time.time()
        try:
            # Không giữ qdrant_lock khi chạy AI: VectorStore đã tự khóa client,
            # giữ thêm khóa ở đây sẽ làm đứng giao diện Admin.
            frame_result = self._res.pipeline.process_frame(frame_bgr)
        except Exception as exc:
            return ServiceResult.failure("RECOGNITION_ERROR", f"Lỗi nhận diện frame: {exc}")

        # Nếu có mặt gặp lỗi hạ tầng (QDRANT_UNAVAILABLE / METADATA_UNAVAILABLE / GENERATION_INCONSISTENT),
        # trả về error_code rõ ràng kèm FrameResult để UI không bao giờ hiểu nhầm thành NO_MATCH.
        for r in frame_result.results:
            if r.status in (
                RecognitionStatus.QDRANT_UNAVAILABLE,
                RecognitionStatus.METADATA_UNAVAILABLE,
                RecognitionStatus.GENERATION_INCONSISTENT,
            ):
                return ServiceResult(
                    ok=False,
                    data=frame_result,
                    error_code=r.status.value.upper(),
                    message=r.error_message or r.display_label,
                )

        return ServiceResult.success(frame_result, message=f"captured_at={ts:.3f}")

    def recognize_image(self, image_path: str) -> ServiceResult[List[RecognitionResult]]:
        try:
            with self._res.qdrant_lock:
                results = self._res.pipeline.process_image(image_path)
            for r in results:
                if r.status in (
                    RecognitionStatus.QDRANT_UNAVAILABLE,
                    RecognitionStatus.METADATA_UNAVAILABLE,
                    RecognitionStatus.GENERATION_INCONSISTENT,
                ):
                    return ServiceResult(
                        ok=False,
                        data=results,
                        error_code=r.status.value.upper(),
                        message=r.error_message or r.display_label,
                    )
            return ServiceResult.success(results)
        except Exception as exc:
            return ServiceResult.failure("RECOGNITION_ERROR", f"Lỗi nhận diện ảnh: {exc}")
