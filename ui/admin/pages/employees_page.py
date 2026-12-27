"""Admin Employees CRUD page (Phase 2)."""

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from application.controllers.admin_controller import AdminController
from application.services.models import EmployeeSummary
from ui.admin.pages.capture_dialog import CaptureDialog
from ui.components.data_table import DataTable
from ui.components.dialogs import show_confirm, show_error, show_info, show_warning
from ui.components.status_badge import StatusBadge


class EmployeeFormDialog(QDialog):
    """Hộp thoại thêm mới hoặc thay thế dữ liệu khuôn mặt nhân viên (xử lý nền)."""

    _save_done = Signal(object)

    def __init__(
        self,
        controller: AdminController,
        mode: str = "create",
        employee_id: str = "",
        full_name: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self.controller = controller
        self.mode = mode  # "create" | "replace"
        self.open_kiosk_requested = False
        self.image_paths: List[str] = []
        self.captured_images: list = []

        is_replace = mode == "replace"
        self.setWindowTitle("Chụp lại khuôn mặt" if is_replace else "Thêm nhân viên mới")
        self.setMinimumWidth(580)

        root = QVBoxLayout(self)
        root.setSpacing(12)
        root.setContentsMargins(24, 22, 24, 22)

        form = QFormLayout()
        self.edt_id = QLineEdit(employee_id)
        self.edt_id.setPlaceholderText("vd: EMP001")
        if is_replace:
            self.edt_id.setReadOnly(True)
        self.edt_id.textChanged.connect(self._update_norm_preview)

        self.lbl_norm = QLabel("")
        self.lbl_norm.setObjectName("MutedLabel")

        self.edt_name = QLineEdit(full_name)
        self.edt_name.setPlaceholderText("vd: Nguyễn Văn A")

        form.addRow("Mã nhân viên", self.edt_id)
        form.addRow("", self.lbl_norm)
        form.addRow("Họ và tên", self.edt_name)
        root.addLayout(form)

        # File picker
        img_header = QHBoxLayout()
        img_header.addWidget(QLabel("Khuôn mặt"))
        img_header.addStretch(1)
        self.btn_camera = QPushButton("Chụp từ camera")
        self.btn_camera.setProperty("variant", "primary")
        self.btn_camera.clicked.connect(self._capture_from_camera)
        img_header.addWidget(self.btn_camera)
        self.btn_pick = QPushButton("Chọn ảnh")
        self.btn_pick.clicked.connect(self._pick_images)
        img_header.addWidget(self.btn_pick)
        self.btn_clear_imgs = QPushButton("Bỏ hết")
        self.btn_clear_imgs.clicked.connect(self._clear_images)
        img_header.addWidget(self.btn_clear_imgs)
        root.addLayout(img_header)

        self.lst_images = QListWidget()
        self.lst_images.setMaximumHeight(140)
        root.addWidget(self.lst_images)

        self.lbl_img_count = QLabel("Chưa có ảnh nào.")
        self.lbl_img_count.setObjectName("MutedLabel")
        root.addWidget(self.lbl_img_count)

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.btn_cancel = QPushButton("Hủy")
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_submit = QPushButton("Lưu khuôn mặt mới" if is_replace else "Đăng ký nhân viên")
        self.btn_submit.setProperty("variant", "primary")
        self.btn_submit.clicked.connect(self._submit)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_submit)
        root.addLayout(btn_row)

        self._save_done.connect(self._on_save_done)
        self._update_norm_preview()

    def _update_norm_preview(self) -> None:
        norm = self.controller.normalize_employee_id(self.edt_id.text())
        self.lbl_norm.setText(f"Sẽ lưu là {norm}" if norm and norm != self.edt_id.text().strip() else "")

    def _pick_images(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Chọn ảnh khuôn mặt",
            "",
            "Images (*.jpg *.jpeg *.png *.bmp *.webp)",
        )
        if not files:
            return
        for f in files:
            if f not in self.image_paths:
                self.image_paths.append(f)
                self.lst_images.addItem(Path(f).name)
        self._update_count()

    def _capture_from_camera(self) -> None:
        if not self.controller.is_initialized:
            show_warning(self, "Chưa sẵn sàng", "Hệ thống đang khởi động, hãy thử lại sau vài giây.")
            return
        dlg = CaptureDialog(self.controller, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._clear_images()
        self.captured_images = dlg.images
        for i in range(len(self.captured_images)):
            self.lst_images.addItem(f"Ảnh từ camera {i + 1}")
        self._update_count()

    def _update_count(self) -> None:
        total = len(self.image_paths) + len(self.captured_images)
        self.lbl_img_count.setText(f"Đã có {total} ảnh." if total else "Chưa có ảnh nào.")

    def _set_busy(self, busy: bool) -> None:
        for btn in (self.btn_submit, self.btn_cancel, self.btn_pick, self.btn_camera, self.btn_clear_imgs):
            btn.setEnabled(not busy)

    def _clear_images(self) -> None:
        self.image_paths.clear()
        self.captured_images = []
        self.lst_images.clear()
        self._update_count()

    def _submit(self) -> None:
        raw_id = self.edt_id.text()
        name = self.edt_name.text().strip()
        sample_count = max(1, len(self.image_paths) + len(self.captured_images))

        val_res = self.controller.validate_employee_input(raw_id, name, samples=sample_count)
        if not val_res.ok:
            show_warning(self, "Thông tin không hợp lệ", val_res.message)
            return

        if not self.image_paths and not self.captured_images:
            show_warning(self, "Thiếu ảnh mẫu", "Hãy bấm 'Chụp từ camera' hoặc chọn ít nhất 1 ảnh khuôn mặt.")
            return

        self._set_busy(True)
        self.lbl_img_count.setText("Đang xử lý ảnh và lưu dữ liệu...")

        self.controller.register_employee_async(
            employee_id=val_res.data or raw_id,
            full_name=name,
            image_paths=list(self.image_paths),
            callback=self._save_done.emit,
            min_samples=1,
            replace_existing=(self.mode == "replace"),
            captured_images=list(self.captured_images),
        )

    def _on_save_done(self, res) -> None:
        self._set_busy(False)
        self._update_count()

        if res.ok:
            self.open_kiosk_requested = show_confirm(
                self,
                "Thành công",
                (res.message or "Cập nhật nhân viên thành công.") + "\n\nMở màn hình chấm công để thử ngay?",
            )
            self.accept()
        else:
            show_error(self, "Thất bại", res.message or "Không thể lưu dữ liệu nhân viên.")


class EmployeesPage(QWidget):
    """Trang quản lý nhân viên: tìm kiếm, thêm mới, thay thế khuôn mặt, xem chi tiết, xóa."""

    route_key = "employees"
    open_kiosk = Signal()

    def __init__(self, controller: AdminController, parent=None):
        super().__init__(parent)
        self.controller = controller
        self._all_employees: List[EmployeeSummary] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(36, 30, 36, 28)
        layout.setSpacing(16)

        header = QHBoxLayout()
        title = QLabel("Nhân viên")
        title.setObjectName("HeadingLabel")
        header.addWidget(title)
        self.badge_count = StatusBadge("", level="info")
        header.addWidget(self.badge_count, 1)
        self.btn_scan = QPushButton("Tìm khuôn mặt trùng")
        self.btn_scan.setToolTip("Tìm các mã nhân viên khác nhau nhưng cùng một khuôn mặt")
        self.btn_scan.clicked.connect(self._scan_duplicates)
        header.addWidget(self.btn_scan)
        self.btn_add = QPushButton("Thêm nhân viên")
        self.btn_add.setProperty("variant", "primary")
        self.btn_add.clicked.connect(self._open_add_dialog)
        header.addWidget(self.btn_add)
        layout.addLayout(header)

        bar = QHBoxLayout()
        bar.setSpacing(10)
        self.edt_search = QLineEdit()
        self.edt_search.setPlaceholderText("Tìm theo mã hoặc họ tên")
        self.edt_search.textChanged.connect(self._apply_filter)
        bar.addWidget(self.edt_search, 1)
        self.btn_refresh = QPushButton("Tải lại")
        self.btn_refresh.clicked.connect(self.refresh_data)
        self.btn_replace = QPushButton("Chụp lại khuôn mặt")
        self.btn_replace.clicked.connect(self._open_replace_dialog)
        self.btn_delete = QPushButton("Xóa")
        self.btn_delete.setProperty("variant", "danger")
        self.btn_delete.clicked.connect(self._delete_selected)
        for btn in (self.btn_refresh, self.btn_replace, self.btn_delete):
            bar.addWidget(btn)
        layout.addLayout(bar)

        self.table = DataTable(["Mã nhân viên", "Họ và tên"], widths=[200, None])
        self.table.itemSelectionChanged.connect(self._update_actions)
        layout.addWidget(self.table, 1)
        self.lbl_status = QLabel("")
        self.lbl_status.setObjectName("MutedLabel")
        layout.addWidget(self.lbl_status)
        self._update_actions()

    def _update_actions(self) -> None:
        chosen = self._selected_employee() is not None
        self.btn_replace.setEnabled(chosen)
        self.btn_delete.setEnabled(chosen)

    def _selected_employee(self) -> Optional[EmployeeSummary]:
        row = self.table.currentRow()
        if row < 0:
            return None
        item = self.table.item(row, 0)
        if item is None:
            return None
        emp_id = item.text().strip()
        return next((e for e in self._all_employees if e.employee_id == emp_id), None)

    def refresh_data(self) -> None:
        if not self.controller.is_initialized:
            self.lbl_status.setText("Ứng dụng đang khởi động.")
            self.badge_count.set_status("Đang khởi động", "neutral")
            return
        res = self.controller.list_employees()
        if not res.ok:
            self.lbl_status.setText(res.message)
            self.badge_count.set_status("Lỗi đọc dữ liệu", "danger")
            self._all_employees = []
            self.table.set_rows([])
            return
        self._all_employees = res.data or []
        self._apply_filter()
        self.lbl_status.setText("" if self._all_employees else "Chưa có ai. Bấm Thêm nhân viên để đăng ký.")

    def _apply_filter(self) -> None:
        kw = self.edt_search.text().strip().lower()
        filtered = [
            e
            for e in self._all_employees
            if not kw or kw in e.employee_id.lower() or kw in e.full_name.lower()
        ]
        rows = [(e.employee_id, e.full_name) for e in filtered]
        self.table.set_rows(rows)
        total = len(self._all_employees)
        self.badge_count.set_status(f"{len(filtered)} trong {total} người" if kw else f"{total} người", "info")
        self._update_actions()

    def _open_add_dialog(self) -> None:
        self._run_form(EmployeeFormDialog(self.controller, mode="create", parent=self))

    def _run_form(self, dlg: EmployeeFormDialog) -> None:
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.refresh_data()
            if dlg.open_kiosk_requested:
                self.open_kiosk.emit()

    def _open_replace_dialog(self) -> None:
        emp = self._selected_employee()
        if emp is None:
            show_warning(self, "Chưa chọn nhân viên", "Chọn một nhân viên trong bảng trước.")
            return
        dlg = EmployeeFormDialog(
            self.controller,
            mode="replace",
            employee_id=emp.employee_id,
            full_name=emp.full_name,
            parent=self,
        )
        self._run_form(dlg)

    def _scan_duplicates(self) -> None:
        if not self.controller.is_initialized:
            show_warning(self, "Chưa sẵn sàng", "Ứng dụng đang khởi động, hãy thử lại sau vài giây.")
            return
        res = self.controller.find_duplicate_faces()
        if not res.ok:
            show_error(self, "Quét thất bại", res.message)
            return
        if not res.data:
            show_info(self, "Không có trùng lặp", "Mỗi mã nhân viên là một khuôn mặt khác nhau.")
            return
        lines = [
            f"• {d['full_name_1']} ({d['employee_id_1']})  ↔  {d['full_name_2']} ({d['employee_id_2']})"
            f"  —  giống {d['similarity'] * 100:.0f}%"
            for d in res.data[:20]
        ]
        show_warning(
            self,
            "Phát hiện khuôn mặt trùng",
            "Các cặp mã sau có vẻ là cùng một người, nên khi chấm công sẽ báo 'Chưa rõ danh tính':\n\n"
            + "\n".join(lines)
            + "\n\nHãy xóa mã đăng ký thừa.",
        )

    def _delete_selected(self) -> None:
        emp = self._selected_employee()
        if emp is None:
            show_warning(self, "Chưa chọn nhân viên", "Chọn một nhân viên trong bảng trước.")
            return
        if not show_confirm(
            self,
            "Xác nhận xóa",
            f"Xóa khuôn mặt đã đăng ký của {emp.full_name} ({emp.employee_id})? Lịch sử chấm công vẫn được giữ.",
        ):
            return
        res = self.controller.delete_employee(emp.employee_id)
        if res.ok:
            show_info(self, "Đã xóa", res.message or f"Đã xóa nhân viên {emp.employee_id}.")
            self.refresh_data()
        else:
            show_error(self, "Xóa thất bại", res.message or "Không thể xóa nhân viên.")
