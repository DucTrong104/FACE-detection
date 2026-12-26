"""
Script khởi động nhanh — chạy file này để bắt đầu.
Tự động kiểm tra môi trường trước khi chạy.

Cách dùng:
  python start.py                  # mở menu chính (GUI)
  python start.py --visualize      # trực quan hóa pipeline vector
  python start.py --register       # đăng ký nhân viên mới
  python start.py --list           # xem danh sách đã đăng ký
  python start.py --delete EMP001  # xóa nhân viên theo mã
  python start.py --check          # kiểm tra môi trường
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
    from core.validation import normalize_employee_id

    raw_id = input("Nhập mã nhân viên (vd: EMP001): ").strip()
    full_name = input("Nhập tên đầy đủ: ").strip()

    try:
        existing_ids = get_existing_employee_ids()
    except Exception as exc:
        print(f"Không thể kiểm tra danh sách nhân viên trong Qdrant: {exc}")
        sys.exit(1)

    ok, msg = validate_employee_input(raw_id, full_name, existing_ids)
    if not ok:
        print(msg)
        sys.exit(1)

    employee_id = normalize_employee_id(raw_id)
    samples = input("Số ảnh cần chụp (mặc định 5): ").strip()
    samples = int(samples) if samples.isdigit() and int(samples) > 0 else 5

    print(f"\nChuẩn bị đăng ký: {full_name} ({employee_id}) — {samples} ảnh")
    print("Nhấn ENTER để bắt đầu...")
    input()

    # Chạy script đăng ký
    script = os.path.join(BASE_DIR, "scripts", "register_employee.py")
    proc = subprocess.run([
        sys.executable, script,
        "--mode", "camera",
        "--id", employee_id,
        "--name", full_name,
        "--samples", str(samples),
    ], check=False)
    if proc.returncode != 0:
        print(f"Đăng ký thất bại hoặc đã bị hủy (mã thoát: {proc.returncode}).")
        sys.exit(proc.returncode)


def run_list():
    """Xem danh sách nhân viên đã đăng ký."""
    script = os.path.join(BASE_DIR, "scripts", "register_employee.py")
    subprocess.run([sys.executable, script, "--list"])


def run_delete(employee_id: str):
    """Xóa nhân viên qua CLI (dùng lại logic an toàn trong register_employee.py)."""
    script = os.path.join(BASE_DIR, "scripts", "register_employee.py")
    proc = subprocess.run([sys.executable, script, "--delete", "--id", employee_id], check=False)
    if proc.returncode != 0:
        sys.exit(proc.returncode)


def run_camera(mode: str = "auto"):
    """Chạy nhận diện real-time từ camera."""
    script = os.path.join(BASE_DIR, "scripts", "test_camera.py")
    cmd = [sys.executable, script]
    if mode in ("check_in", "check_out"):
        cmd.extend(["--mode", mode])
    subprocess.run(cmd)


def get_existing_employee_ids() -> set:
    """Lấy tập mã nhân viên đã đăng ký từ Qdrant (fail-closed: không nuốt lỗi)."""
    from core.validation import normalize_employee_id

    return {
        normalize_employee_id(str(e.get("employee_id", "")))
        for e in get_all_employees_list()
        if str(e.get("employee_id", "")).strip()
    }


def get_all_employees_list() -> list:
    """Lấy danh sách nhân viên từ Qdrant (fail-closed: để lỗi kết nối nổi lên caller)."""
    from core.vector_store import VectorStore

    store = VectorStore()
    try:
        store.initialize()
        return list(store.get_all_employees())
    finally:
        store.close()


def delete_employee_record(
    employee_id: str,
    store_factory=None,
    image_deleter=None,
    lock_factory=None,
) -> tuple:
    """
    Xóa dữ liệu sinh trắc học của nhân viên (vector Qdrant + thư mục ảnh thô),
    giữ nguyên lịch sử chấm công trong SQLite.

    Returns:
        (deleted_vector_count, deleted_image_dir)
    """
    from core.pipeline import delete_employee_images
    from core.validation import normalize_employee_id, validate_employee_id
    from core.vector_store import VectorStore, acquire_registration_lock

    ok, err = validate_employee_id(employee_id)
    if not ok:
        raise ValueError(err)
    norm_id = normalize_employee_id(employee_id)

    make_store = store_factory or VectorStore
    remove_images = image_deleter or delete_employee_images
    make_lock = lock_factory or acquire_registration_lock

    with make_lock():
        store = make_store()
        try:
            store.initialize()
            points = store.get_employee_points(norm_id)
            deleted_vectors = store.delete_employee(norm_id) if points else 0
        finally:
            store.close()
        deleted_imgs = bool(remove_images(norm_id))

    if deleted_vectors == 0 and not deleted_imgs:
        raise LookupError(f"Không tìm thấy dữ liệu sinh trắc học của nhân viên '{norm_id}'.")
    return deleted_vectors, deleted_imgs


def validate_employee_input(employee_id: str, full_name: str, existing_ids: set) -> tuple:
    """Kiểm tra Mã nhân viên và Họ tên hợp lệ, không trùng lặp."""
    from core.validation import normalize_employee_id, validate_employee_id, validate_full_name

    ok_id, msg_id = validate_employee_id(employee_id)
    if not ok_id:
        return False, msg_id
    ok_name, msg_name = validate_full_name(full_name)
    if not ok_name:
        return False, msg_name

    emp_id = normalize_employee_id(employee_id)
    normalized_existing = {normalize_employee_id(str(x)) for x in existing_ids}
    if emp_id in normalized_existing:
        return False, f"Mã nhân viên '{emp_id}' đã tồn tại. Vui lòng nhập mã khác."
    return True, ""


def build_register_command(base_dir: str, employee_id: str, full_name: str) -> list:
    """Tạo câu lệnh chạy register_employee.py ở chế độ camera."""
    from core.validation import normalize_employee_id

    return [
        sys.executable,
        os.path.join(base_dir, "scripts", "register_employee.py"),
        "--mode", "camera",
        "--id", normalize_employee_id(employee_id),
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
    """Hiển thị menu chính Tkinter với các chức năng chính."""
    import tkinter as tk
    from tkinter import messagebox, ttk

    root = tk.Tk()
    root.title("OLPAI — Hệ thống Chấm công Khuôn mặt")
    root.geometry("420x400")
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
            try:
                existing = get_existing_employee_ids()
            except Exception as exc:
                messagebox.showerror(
                    "Lỗi kết nối Qdrant",
                    f"Không thể kiểm tra trùng mã nhân viên:\n{exc}",
                    parent=dlg,
                )
                return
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

    def _open_delete_employee_dialog():
        try:
            employees = get_all_employees_list()
        except Exception as exc:
            messagebox.showerror(
                "Lỗi kết nối Qdrant",
                f"Không thể tải danh sách nhân viên:\n{exc}",
                parent=root,
            )
            return

        if not employees:
            messagebox.showinfo("Thông báo", "Chưa có nhân viên nào được đăng ký.", parent=root)
            return

        employees.sort(key=lambda e: str(e.get("employee_id", "")))

        dlg = tk.Toplevel(root)
        dlg.title("Xóa nhân viên")
        dlg.geometry("500x360")
        dlg.minsize(420, 280)
        dlg.transient(root)
        dlg.grab_set()

        box = ttk.Frame(dlg, padding=14)
        box.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            box,
            text="Chọn nhân viên cần xóa (lịch sử chấm công vẫn được giữ lại):",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(0, 8))

        tree_frame = ttk.Frame(box)
        tree_frame.pack(fill=tk.BOTH, expand=True)

        cols = ("employee_id", "full_name", "sample_count")
        tree = ttk.Treeview(tree_frame, columns=cols, show="headings", selectmode="browse")
        tree.heading("employee_id", text="Mã NV")
        tree.heading("full_name", text="Họ và tên")
        tree.heading("sample_count", text="Số mẫu")
        tree.column("employee_id", width=110, anchor="center")
        tree.column("full_name", width=250, anchor="w")
        tree.column("sample_count", width=80, anchor="center")

        scrollbar = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        for emp in employees:
            tree.insert(
                "",
                tk.END,
                values=(
                    emp.get("employee_id", ""),
                    emp.get("full_name", ""),
                    emp.get("sample_count", 0),
                ),
            )

        def _confirm_delete():
            selected = tree.selection()
            if not selected:
                messagebox.showwarning("Chưa chọn nhân viên", "Vui lòng chọn một nhân viên để xóa.", parent=dlg)
                return

            item_id = selected[0]
            emp_id, full_name, sample_count = tree.item(item_id, "values")
            ok_confirm = messagebox.askyesno(
                "Xác nhận xóa",
                f"Bạn có chắc chắn muốn xóa nhân viên:\n\n"
                f"  • Mã NV: {emp_id}\n"
                f"  • Họ tên: {full_name}\n"
                f"  • Số mẫu: {sample_count}\n\n"
                f"Vector khuôn mặt và thư mục ảnh đăng ký sẽ bị xóa.\n"
                f"Lịch sử chấm công trong SQLite vẫn được giữ nguyên.",
                parent=dlg,
            )
            if not ok_confirm:
                return

            try:
                deleted_vectors, deleted_imgs = delete_employee_record(str(emp_id))
            except Exception as exc:
                messagebox.showerror("Lỗi xóa nhân viên", f"Không thể xóa '{emp_id}':\n{exc}", parent=dlg)
                return

            tree.delete(item_id)
            detail = f"Đã xóa {deleted_vectors} vector"
            if deleted_imgs:
                detail += " và thư mục ảnh thô"
            messagebox.showinfo(
                "Thành công",
                f"{detail} của {full_name} ({emp_id}).\nLịch sử chấm công được giữ nguyên.",
                parent=dlg,
            )
            if not tree.get_children():
                dlg.destroy()

        btn_row = ttk.Frame(box)
        btn_row.pack(fill=tk.X, pady=(12, 0))
        ttk.Button(btn_row, text="Xóa nhân viên đã chọn", command=_confirm_delete).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_row, text="Đóng", command=dlg.destroy).pack(side=tk.RIGHT)

    buttons = [
        ("1. Thêm nhân viên", _open_add_employee_dialog),
        ("2. Xem danh sách nhân viên", lambda: _launch([os.path.join(BASE_DIR, "scripts", "register_employee.py"), "--list"])),
        ("3. Xóa nhân viên", _open_delete_employee_dialog),
        ("4. Check In", lambda: _launch([os.path.join(BASE_DIR, "scripts", "test_camera.py"), "--mode", "check_in"])),
        ("5. Check Out", lambda: _launch([os.path.join(BASE_DIR, "scripts", "test_camera.py"), "--mode", "check_out"])),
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
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--register",   action="store_true", help="Đăng ký nhân viên mới qua camera")
    mode_group.add_argument("--list",       action="store_true", help="Xem danh sách nhân viên đã đăng ký")
    mode_group.add_argument("--delete",     metavar="EMPLOYEE_ID", help="Xóa dữ liệu sinh trắc học của nhân viên theo mã")
    mode_group.add_argument("--ui",         action="store_true", help="Mở giao diện v2.0 (Kiosk + Admin có mật khẩu)")
    mode_group.add_argument("--check-duplicates", action="store_true", help="Tìm một khuôn mặt bị đăng ký dưới nhiều mã")
    mode_group.add_argument("--check",      action="store_true", help="Chỉ kiểm tra môi trường")
    mode_group.add_argument("--attendance", action="store_true", help="Xem bảng chấm công hôm nay (GMT+7)")
    mode_group.add_argument("--dashboard",  action="store_true", help="Mở giao diện quản lý & xuất báo cáo chấm công")
    mode_group.add_argument(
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

    if args.ui:
        sys.exit(subprocess.run([sys.executable, "-m", "ui.app"], check=False).returncode)
    if args.check_duplicates:
        script = os.path.join(BASE_DIR, "scripts", "register_employee.py")
        sys.exit(subprocess.run([sys.executable, script, "--check-duplicates"], check=False).returncode)

    if args.register:
        run_register()
    elif args.list:
        run_list()
    elif args.delete:
        run_delete(args.delete)
    elif args.attendance:
        run_attendance()
    elif args.dashboard:
        subprocess.run([sys.executable, os.path.join(BASE_DIR, "scripts", "admin_dashboard.py")], check=False)
    elif args.visualize:
        print("Khởi động trực quan hóa pipeline vector...")
        print("Phím: Q=thoát  F=freeze  +/-=điều chỉnh ngưỡng  S=screenshot")
        print()
        run_visualize()
    else:
        run_main_menu()


if __name__ == "__main__":
    main()
