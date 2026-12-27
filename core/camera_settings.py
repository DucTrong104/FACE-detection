"""Thiết lập camera riêng của từng máy, lưu ở data/config/camera.json."""

import json
from pathlib import Path
from typing import Optional

from loguru import logger

from core.config import config


def _settings_path() -> Path:
    return Path(config.CONFIG_DIR) / "camera.json"


def load_camera_mirrored(path: Optional[Path] = None) -> bool:
    """True nếu driver webcam đã lật gương ảnh sẵn (trái/phải bị ngược)."""
    target = path or _settings_path()
    try:
        return json.loads(target.read_text(encoding="utf-8")).get("mirrored") is True
    except FileNotFoundError:
        return False
    except (OSError, ValueError, AttributeError) as exc:
        logger.warning(f"Không đọc được {target}, dùng mặc định: {exc}")
        return False


def save_camera_mirrored(mirrored: bool, path: Optional[Path] = None) -> None:
    target = path or _settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps({"mirrored": bool(mirrored)}), encoding="utf-8")
    tmp.replace(target)
