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
import tempfile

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


def run_camera(mode: str = "auto"):
    """Chạy nhận diện real-time từ camera."""
    script = os.path.join(BASE_DIR, "scripts", "test_camera.py")
    cmd = [sys.executable, script]
    if mode in ("check_in", "check_out"):
        cmd.extend(["--mode", mode])
    subprocess.run(cmd)


def get_existing_employee_ids() -> set:
    """Lấy tập mã nhân viên đã đăng ký từ Qdrant."""
    store = None
    try:
        from core.vector_store import VectorStore
        store = VectorStore()
        store.initialize()
        return {str(e.get("employee_id", "")).strip() for e in store.get_all_employees()}
    except Exception:
        return set()
    finally:
        if store is not None:
            store.close()


def validate_employee_input(employee_id: str, full_name: str, existing_ids: set) -> tuple:
    """Kiểm tra Mã nhân viên và Họ tên hợp lệ, không trùng lặp."""
    emp_id = (employee_id or "").strip()
    name = (full_name or "").strip()
    if not emp_id or not name:
        return False, "Vui lòng nhập đầy đủ Mã nhân viên và Họ và tên."
    if emp_id in existing_ids:
        return False, f"Mã nhân viên '{emp_id}' đã tồn tại. Vui lòng nhập mã khác."
    return True, ""


def build_register_command(base_dir: str, employee_id: str, full_name: str) -> list:
    """Tạo câu lệnh chạy register_employee.py ở chế độ camera."""
    return [
        sys.executable,
        os.path.join(base_dir, "scripts", "register_employee.py"),
        "--mode", "camera",
        "--id", employee_id.strip(),
        "--name", full_name.strip(),
    ]


def run_register_flow(cmd: list, runner=subprocess.run, error_file: str | None = None) -> tuple:
    """Chạy tiến trình đăng ký và trả về (thành_công, thông_báo)."""
    try:
        if error_file:
            env = os.environ.copy()
            env["OLPAI_REGISTER_ERROR_FILE"] = error_file
            proc = runner(cmd, check=False, env=env)
        else:
            proc = runner(cmd, check=False)

        if proc.returncode == 0:
            return True, "Đăng ký nhân viên hoàn tất."

        if error_file and os.path.exists(error_file):
            try:
                with open(error_file, "r", encoding="utf-8") as f:
                    detail = f.read().strip()
                if detail:
                    return False, detail
            except Exception:
                pass

        return False, "Đăng ký nhân viên đã bị hủy hoặc không thành công."
    except Exception as exc:
        return False, f"Không thể khởi chạy đăng ký:\n{exc}"


def run_main_menu():
    """Hiển thị menu chính Tkinter với 4 chức năng chính."""
    import tkinter as tk
    from tkinter import messagebox, ttk

    root = tk.Tk()
    root.title("OLPAI — Hệ thống Chấm công Khuôn mặt")
    root.geometry("420x340")
    root.resizable(False, False)

    frame = ttk.Frame(root, padding=20)
    frame.pack(fill=tk.BOTH, expand=True)

    ttk.Label(
        frame,
        text="OLPAI — MENU CHÍNH",
        font=("Segoe UI", 14, "bold"),
    ).pack(pady=(0, 16))

    def _launch(cmd_args):
        root.withdraw()
        try:
            subprocess.run([sys.executable] + cmd_args, check=False)
        except Exception as exc:
            messagebox.showerror("Lỗi khởi chạy", f"Không thể mở chức năng:\n{exc}")
        finally:
            root.deiconify()

    def _open_add_employee_dialog():
        dlg = tk.Toplevel(root)
        dlg.title("Thêm nhân viên mới")
        dlg.geometry("380x200")
        dlg.resizable(False, False)
        dlg.transient(root)
        dlg.grab_set()

        box = ttk.Frame(dlg, padding=16)
        box.pack(fill=tk.BOTH, expand=True)

        ttk.Label(box, text="Mã nhân viên:").grid(row=0, column=0, sticky="w", pady=6)
        var_id = tk.StringVar()
        ent_id = ttk.Entry(box, textvariable=var_id, width=26)
        ent_id.grid(row=0, column=1, pady=6)
        ent_id.focus_set()

        ttk.Label(box, text="Họ và tên:").grid(row=1, column=0, sticky="w", pady=6)
        var_name = tk.StringVar()
        ttk.Entry(box, textvariable=var_name, width=26).grid(row=1, column=1, pady=6)

        def _submit():
            emp_id = var_id.get().strip()
            name = var_name.get().strip()
            existing = get_existing_employee_ids()
            ok, msg = validate_employee_input(emp_id, name, existing)
            if not ok:
                messagebox.showerror("Thông tin không hợp lệ", msg, parent=dlg)
                return

            dlg.destroy()
            root.withdraw()
            err_fd, err_path = tempfile.mkstemp(prefix="olpai_reg_err_", suffix=".txt")
            os.close(err_fd)
            try:
                cmd = build_register_command(BASE_DIR, emp_id, name)
                success, status_msg = run_register_flow(cmd, error_file=err_path)
            finally:
                try:
                    if os.path.exists(err_path):
                        os.remove(err_path)
                except OSError:
                    pass
                root.deiconify()

            if success:
                messagebox.showinfo("Thành công", status_msg, parent=root)
            else:
                messagebox.showerror("Lỗi đăng ký", status_msg, parent=root)

        btn_row = ttk.Frame(box)
        btn_row.grid(row=2, column=0, columnspan=2, pady=(16, 0))
        ttk.Button(btn_row, text="Xác nhận", command=_submit).pack(side=tk.LEFT, padx=8)
        ttk.Button(btn_row, text="Hủy", command=dlg.destroy).pack(side=tk.LEFT, padx=8)

    buttons = [
        ("1. Thêm nhân viên", _open_add_employee_dialog),
        ("2. Xem danh sách nhân viên", lambda: _launch([os.path.join(BASE_DIR, "scripts", "register_employee.py"), "--list"])),
        ("3. Check In", lambda: _launch([os.path.join(BASE_DIR, "scripts", "test_camera.py"), "--mode", "check_in"])),
        ("4. Check Out", lambda: _launch([os.path.join(BASE_DIR, "scripts", "test_camera.py"), "--mode", "check_out"])),
    ]

    for label, action in buttons:
        ttk.Button(
            frame,
            text=label,
            command=action,
        ).pack(fill=tk.X, pady=5, ipady=6)

    ttk.Button(frame, text="Thoát", command=root.destroy).pack(fill=tk.X, pady=(14, 0), ipady=5)
    root.mainloop()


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
        run_main_menu()


if __name__ == "__main__":
    main()
