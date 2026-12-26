"""
Tải model chống giả mạo MiniFASNet (ONNX) vào models/antispoof/ và kiểm tra SHA-256.

Cách dùng:
    python scripts/download_antispoof.py
"""

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.antispoof import antispoof_model_dir  # noqa: E402

BASE_URL = "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/"
SHA256 = {
    "MiniFASNetV2.onnx": "b32929adc2d9c34b9486f8c4c7bc97c1b69bc0ea9befefc380e4faae4e463907",
    "MiniFASNetV1SE.onnx": "ebab7f90c7833fbccd46d3a555410e78d969db5438e169b6524be444862b3676",
}


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    out_dir = antispoof_model_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        dest = out_dir / name
        if dest.is_file() and _digest(dest) == expected:
            print(f"Đã có sẵn: {dest}")
            continue
        tmp = dest.with_suffix(".tmp")
        print(f"Đang tải {name} ...")
        try:
            urllib.request.urlretrieve(BASE_URL + name, tmp)
        except OSError as exc:
            print(f"Tải thất bại: {exc}", file=sys.stderr)
            return 1
        if _digest(tmp) != expected:
            tmp.unlink()
            print(f"Sai mã SHA-256, đã bỏ file {name}.", file=sys.stderr)
            return 1
        os.replace(tmp, dest)
        print(f"Đã lưu: {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
