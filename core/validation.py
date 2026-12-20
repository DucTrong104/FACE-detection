"""
Module kiểm tra và chuẩn hóa dữ liệu đầu vào dùng chung cho toàn hệ thống
(GUI, CLI, batch registration, xóa nhân viên và pipeline).

Module này không import InsightFace hay Qdrant để đảm bảo khởi động nhanh.
"""

import re
from typing import Tuple

EMPLOYEE_ID_PATTERN = r"^[A-Za-z0-9_-]{1,32}$"
DEFAULT_EMPLOYEE_ID_PATTERN = EMPLOYEE_ID_PATTERN
_EMPLOYEE_ID_REGEX = re.compile(EMPLOYEE_ID_PATTERN)

BATCH_FOLDER_DELIMITER = "__"

WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(0, 10)}
    | {f"LPT{i}" for i in range(0, 10)}
)

_FORBIDDEN_PATH_CHARS = frozenset('/\\:*?"<>|')


def normalize_employee_id(employee_id: str) -> str:
    """Chuẩn hóa mã nhân viên: bỏ khoảng trắng đầu/cuối và chuyển thành chữ in hoa."""
    return (employee_id or "").strip().upper()


def validate_employee_id(employee_id: str) -> Tuple[bool, str]:
    """
    Kiểm tra định dạng mã nhân viên an toàn cho cả database và tên thư mục Windows.
    Trả về (hợp_lệ, thông_báo_lỗi).
    """
    raw = (employee_id or "").strip()
    if not raw:
        return False, "Mã nhân viên không được để trống."

    if ".." in raw or any(ch in _FORBIDDEN_PATH_CHARS or ord(ch) < 32 for ch in raw):
        return False, f"Mã nhân viên '{raw}' chứa ký tự đường dẫn không hợp lệ."

    if BATCH_FOLDER_DELIMITER in raw:
        return False, (
            f"Mã nhân viên '{raw}' không được chứa '{BATCH_FOLDER_DELIMITER}' "
            f"(dùng làm dấu phân cách thư mục batch)."
        )

    if not _EMPLOYEE_ID_REGEX.fullmatch(raw):
        return False, (
            f"Mã nhân viên '{raw}' không hợp lệ: chỉ gồm chữ, số, '-', '_' "
            f"và dài 1–32 ký tự (vd: EMP001)."
        )

    norm = normalize_employee_id(raw)
    if norm in WINDOWS_RESERVED_NAMES:
        return False, (
            f"Mã nhân viên '{raw}' trùng tên thiết bị hệ thống Windows ({norm}). "
            f"Vui lòng chọn mã khác."
        )

    return True, ""


def validate_full_name(full_name: str) -> Tuple[bool, str]:
    """Kiểm tra họ tên: không rỗng, không chứa ký tự điều khiển, tối đa 100 ký tự."""
    name = (full_name or "").strip()
    if not name:
        return False, "Họ và tên không được để trống."
    if len(name) > 100:
        return False, "Họ và tên quá dài (tối đa 100 ký tự)."
    if any(ord(ch) < 32 for ch in name):
        return False, "Họ và tên chứa ký tự điều khiển không hợp lệ."
    return True, ""


def validate_sample_count(samples: int) -> Tuple[bool, str]:
    """Kiểm tra số lượng mẫu ảnh chụp phải là số nguyên dương."""
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        return False, "Số lượng ảnh mẫu (--samples) phải là số nguyên dương (>= 1)."
    if samples > 100:
        return False, "Số lượng ảnh mẫu (--samples) tối đa là 100."
    return True, ""


def parse_batch_folder_name(folder_name: str) -> Tuple[bool, str, str, str]:
    """
    Phân tách tên thư mục đăng ký hàng loạt theo quy ước `<employee_id>__<full_name>`.

    Trả về `(hợp_lệ, employee_id_đã_chuẩn_hóa, full_name, thông_báo_lỗi)`.
    """
    raw_folder = (folder_name or "").strip()
    if BATCH_FOLDER_DELIMITER not in raw_folder:
        return False, "", "", (
            f"Tên thư mục '{folder_name}' thiếu dấu phân cách '{BATCH_FOLDER_DELIMITER}'. "
            f"Định dạng đúng: <employee_id>{BATCH_FOLDER_DELIMITER}<ten_nhan_vien> "
            f"(vd: EMP_001__Nguyen_Van_A)."
        )

    raw_id, raw_name = raw_folder.split(BATCH_FOLDER_DELIMITER, 1)
    if BATCH_FOLDER_DELIMITER in raw_name:
        return False, "", "", (
            f"Tên thư mục '{folder_name}' chứa nhiều hơn một dấu phân cách "
            f"'{BATCH_FOLDER_DELIMITER}' (không rõ ràng giữa mã NV và họ tên)."
        )
    ok_id, err_id = validate_employee_id(raw_id)
    if not ok_id:
        return False, "", "", err_id

    clean_name = " ".join(raw_name.replace("_", " ").split())
    ok_name, err_name = validate_full_name(clean_name)
    if not ok_name:
        return False, "", "", err_name

    return True, normalize_employee_id(raw_id), clean_name, ""
