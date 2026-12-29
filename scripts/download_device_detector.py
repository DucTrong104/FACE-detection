"""
Tải model phát hiện thiết bị giả mạo (YOLOv8n COCO ONNX, ~12 MB) vào models/antispoof/yolov8n.onnx.

Cách dùng:
    python scripts/download_device_detector.py
"""

import os
import sys
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.device_spoof_detector import device_model_path  # noqa: E402

URLS = (
    "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx",
    "https://huggingface.co/undeadrewrite/tessera-models/resolve/main/yolov8n.onnx",
)


def main() -> int:
    dest = device_model_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        print(f"Đã có sẵn: {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
        return 0

    tmp = dest.with_suffix(".tmp")
    last_err = None
    for url in URLS:
        print(f"Đang tải {dest.name} từ {url} ...")
        try:
            urllib.request.urlretrieve(url, tmp)
            if tmp.stat().st_size < 1_000_000:
                raise OSError("File tải về quá nhỏ, không hợp lệ.")
            os.replace(tmp, dest)
            print(f"Đã lưu: {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
            return 0
        except OSError as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink()
            print(f"Thử nguồn kế tiếp (lỗi: {exc})", file=sys.stderr)

    print(f"Tải thất bại: {last_err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
