"""
[ADD] Module kiểm tra dữ liệu đầu vào dùng chung (nhẹ, không import model/Qdrant).

Lý do tách riêng:
  - Trước đây kiểm tra mã nhân viên nằm rải rác (start.py chỉ kiểm tra rỗng/trùng,
    CLI chỉ kiểm tra trùng ở 1 chế độ, pipeline không kiểm tra gì).
  - Gom về một chỗ → mọi cửa đăng ký (GUI, CLI, batch, pipeline) dùng CÙNG quy tắc.
  - Không import insightface/qdrant → start.py và unit test import được rất nhanh.
"""

import os
import re
from typing import Tuple

# Mặc định: chữ/số/gạch ngang/gạch dưới, 1–32 ký tự. Có thể override qua .env.
DEFAULT_EMPLOYEE_ID_PATTERN = r"^[A-Za-z0-9_-]{1,32}$"


def _pattern() -> str:
    return os.getenv("EMPLOYEE_ID_PATTERN", DEFAULT_EMPLOYEE_ID_PATTERN)


def validate_employee_id(employee_id: str) -> Tuple[bool, str]:
    """Kiểm tra định dạng mã nhân viên. Trả về (hợp_lệ, thông_báo_lỗi)."""
    emp_id = (employee_id or "").strip()
    if not emp_id:
        return False, "Mã nhân viên không được để trống."
    if not re.fullmatch(_pattern(), emp_id):
        return False, (
            f"Mã nhân viên '{emp_id}' không hợp lệ: chỉ gồm chữ, số, '-', '_' "
            f"và dài 1–32 ký tự (vd: EMP001)."
        )
    return True, ""


def validate_full_name(full_name: str) -> Tuple[bool, str]:
    """Kiểm tra họ tên: không rỗng, không quá dài (tránh vỡ giao diện/báo cáo)."""
    name = (full_name or "").strip()
    if not name:
        return False, "Họ và tên không được để trống."
    if len(name) > 100:
        return False, "Họ và tên quá dài (tối đa 100 ký tự)."
    return True, ""
