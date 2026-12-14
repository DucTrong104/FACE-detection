"""
Script khởi động nhanh — chạy file này để bắt đầu.
Tự động kiểm tra môi trường trước khi chạy.

Cách dùng:
  python start.py               # camera nhận diện real-time
  python start.py --visualize   # trực quan hóa pipeline vector
  python start.py --register    # đăng ký nhân viên mới
  python start.py --list        # xem danh sách đã đăng ký
  python start.py --check       # kiểm tra môi trường
"""

import sys
import os
import argparse
import subprocess

# Thư mục chứa start.py (luôn đúng dù chạy từ đâu)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

# Chuyển working directory về đúng thư mục dự án
os.chdir(BASE_DIR)


def check_environment():
    """Kiểm tra môi trường trước khi chạy."""
    print("=" * 50)
    print("Kiểm tra môi trường...")
    print("=" * 50)

    # Python version
    pv = sys.version_info
    print(f"  Python     : {pv.major}.{pv.minor}.{pv.micro}", end="")
    if pv.major == 3 and pv.minor >= 10:
        print(" ✓")
    else:
        print(" ✗ (cần Python 3.10+)")

    # Các thư viện bắt buộc
    packages = {
        "insightface"   : "insightface",
        "onnxruntime"   : "onnxruntime",
        "cv2"           : "opencv-python",
        "qdrant_client" : "qdrant-client",
        "numpy"         : "numpy",
        "skimage"       : "scikit-image",
    }

    all_ok = True
    for module, pkg in packages.items():
        try:
            __import__(module)
            print(f"  {pkg:<20}: ✓")
        except ImportError:
            print(f"  {pkg:<20}: ✗  → pip install {pkg}")
            all_ok = False

    if not all_ok:
        print("\nCài thiếu thư viện:")
        print("  pip install -r requirements.txt")
        sys.exit(1)

    # Config
    from core.config import config
    print(f"\n  Model      : {config.INSIGHTFACE_MODEL}")
    print(f"  Provider   : {config.ACTIVE_PROVIDER}  ({', '.join(config.PROVIDERS)})")
    print(f"  Threshold  : {config.SIMILARITY_THRESHOLD}")
    print(f"  Qdrant     : {config.QDRANT_MODE}")
    print("=" * 50)
    print()


def run_register():
    """Đăng ký nhân viên mới qua camera."""
    employee_id = input("Nhập mã nhân viên (vd: EMP001): ").strip()
    if not employee_id:
        print("Mã nhân viên không được để trống")
        sys.exit(1)

    full_name = input("Nhập tên đầy đủ: ").strip()
    if not full_name:
        print("Tên không được để trống")
        sys.exit(1)

    samples = input("Số ảnh cần chụp (mặc định 5): ").strip()
    samples = int(samples) if samples.isdigit() else 5

    print(f"\nChuẩn bị đăng ký: {full_name} ({employee_id}) — {samples} ảnh")
    print("Nhấn ENTER để bắt đầu...")
    input()

    # Chạy script đăng ký
    script = os.path.join(BASE_DIR, "scripts", "register_employee.py")
    subprocess.run([
        sys.executable, script,
        "--mode", "camera",
        "--id", employee_id,
        "--name", full_name,
        "--samples", str(samples),
    ])


def run_list():
    """Xem danh sách nhân viên đã đăng ký."""
    script = os.path.join(BASE_DIR, "scripts", "register_employee.py")
    subprocess.run([sys.executable, script, "--list"])


def run_camera():
    """Chạy nhận diện real-time từ camera."""
    script = os.path.join(BASE_DIR, "scripts", "test_camera.py")
    subprocess.run([sys.executable, script])


def run_visualize():
    """Chạy trực quan hóa pipeline vector."""
    script = os.path.join(BASE_DIR, "scripts", "visualize_pipeline.py")
    subprocess.run([sys.executable, script])


def run_attendance():
    """Xem báo cáo chấm công hôm nay."""
    sys.path.insert(0, BASE_DIR)
    from core.attendance_db import AttendanceDB
    db = AttendanceDB()
    db.print_today()


def main():
    parser = argparse.ArgumentParser(
        description="Hệ thống nhận diện khuôn mặt",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--register",   action="store_true", help="Đăng ký nhân viên mới qua camera")
    parser.add_argument("--list",       action="store_true", help="Xem danh sách nhân viên đã đăng ký")
    parser.add_argument("--check",      action="store_true", help="Chỉ kiểm tra môi trường")
    parser.add_argument("--attendance", action="store_true", help="Xem bảng chấm công hôm nay (GMT+7)")
    parser.add_argument("--dashboard",  action="store_true", help="Mở giao diện quản lý & xuất báo cáo chấm công")
    parser.add_argument(
        "--visualize", action="store_true",
        help=(
            "Trực quan hóa pipeline vector:\n"
            "  - Heatmap vector 512 chiều\n"
            "  - Bar chart similarity với từng người trong DB\n"
            "  - Đường ngưỡng + phán quyết NHAN DIEN / NGUOI MOI\n"
            "  Phím: F=freeze  +/-=ngưỡng  S=screenshot"
        ),
    )
    args = parser.parse_args()

    check_environment()

    if args.check:
        print("Môi trường OK!")
        return

    if args.register:
        run_register()
    elif args.list:
        run_list()
    elif args.attendance:
        run_attendance()
    elif args.dashboard:
        subprocess.run([sys.executable, "scripts/admin_dashboard.py"])
    elif args.visualize:
        print("Khởi động trực quan hóa pipeline vector...")
        print("Phím: Q=thoát  F=freeze  +/-=điều chỉnh ngưỡng  S=screenshot")
        print()
        run_visualize()
    else:
        print("Khởi động nhận diện real-time...")
        print("Dùng --visualize để xem pipeline vector chi tiết")
        print()
        run_camera()


if __name__ == "__main__":
    main()
