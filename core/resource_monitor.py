"""
OLPAI v1.5.0 — Lightweight Resource Monitor (zero external dependencies).

Đo RAM tiến trình hiện tại trên Windows bằng ctypes (hoặc fallback an toàn),
không làm ảnh hưởng đến luồng xử lý camera real-time.
"""

import ctypes
import os
from typing import Dict


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_memory_mb() -> float:
    """Trả về dung lượng RAM (MB) mà tiến trình hiện tại đang sử dụng."""
    if os.name != "nt":
        return 0.0
    try:
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def get_resource_snapshot() -> Dict[str, float]:
    """Lấy snapshot tài nguyên nhẹ (RAM MB, số CPU logical)."""
    return {
        "ram_mb": get_process_memory_mb(),
        "cpu_count": float(os.cpu_count() or 1),
    }
