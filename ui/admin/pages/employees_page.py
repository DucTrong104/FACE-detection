"""Admin Employees CRUD page (Phase 2)."""

from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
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
        self.setWindowTitle("Thay thế dữ liệu khuôn mặt" if is_replace else "Thêm nhân viên mới")
        self.setMinimumWidth(580)

        root = QVBoxLayout(self)
        root.setSpacing(12)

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

        form.addRow("Mã nhân viên:", self.edt_id)
        form.addRow("", self.lbl_norm)
        form.addRow("Họ và tên:", self.edt_name)
        root.addLayout(form)

        # File picker
        img_header = QHBoxLayout()
        img_header.addWidget(QLabel("Ảnh khuôn mặt đăng ký:"))
        img_header.addStretch(1)
        self.btn_camera = QPushButton("Chụp từ camera")
        self.btn_camera.setProperty("variant", "primary")
        self.btn_camera.clicked.connect(self._capture_from_camera)
        img_header.addWidget(self.btn_camera)
        self.btn_pick = QPushButton("Chọn ảnh...")
        self.btn_pick.clicked.connect(self._pick_images)
        img_header.addWidget(self.btn_pick)
        self.btn_clear_imgs = QPushButton("Xóa danh sách")
        self.btn_clear_imgs.clicked.connect(self._clear_images)
        img_header.addWidget(self.btn_clear_imgs)
        root.addLayout(img_header)

        self.lst_images = QListWidget()
        self.lst_images.setMaximumHeight(140)
        root.addWidget(self.lst_images)

        self.lbl_img_count = QLabel("Chưa chọn ảnh nào.")
        self.lbl_img_count.setObjectName("MutedLabel")
        root.addWidget(self.lbl_img_count)

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.btn_cancel = QPushButton("Hủy")
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_submit = QPushButton("Thay thế dữ liệu" if is_replace else "Đăng ký nhân viên")
        self.btn_submit.setProperty("variant", "primary")
        self.btn_submit.clicked.connect(self._submit)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_submit)
        root.addLayout(btn_row)

        self._save_done.connect(self._on_save_done)
        self._update_norm_preview()

    def _update_norm_preview(self) -> None:
        norm = self.controller.normalize_employee_id(self.edt_id.text())
        self.lbl_norm.setText(f"Mã chuẩn hóa: {norm}" if norm else "")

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


class EmployeeDetailDialog(QDialog):
    """Hộp thoại xem chi tiết vector và metadata của một nhân viên."""

    def __init__(self, detail: Dict, parent=None):
        super().__init__(parent)
        emp_id = detail.get("employee_id", "")
        self.setWindowTitle(f"Chi tiết nhân viên — {emp_id}")
        self.setMinimumSize(480, 360)

        root = QVBoxLayout(self)
        root.setSpacing(10)

        info = QFormLayout()
        info.addRow("Mã nhân viên:", QLabel(str(emp_id)))
        info.addRow("Họ và tên:", QLabel(str(detail.get("full_name", ""))))
        info.addRow("Số mẫu vector:", QLabel(str(detail.get("sample_count", 0))))
        meta = detail.get("metadata") or {}
        if meta:
            info.addRow("Generation:", QLabel(str(meta.get("active_generation", "—"))))
            info.addRow("Model:", QLabel(str(meta.get("model_version", "—"))))
        root.addLayout(info)

        root.addWidget(QLabel("Danh sách point trong Qdrant:"))
        table = DataTable(["Point ID", "Sample Index", "Model Version"])
        rows = []
        for p in detail.get("points", []):
            rows.append((
                p.get("point_id", ""),
                p.get("sample_index", ""),
                p.get("model_version", ""),
            ))
        table.set_rows(rows)
        root.addWidget(table, 1)

        btn_close = QPushButton("Đóng")
        btn_close.clicked.connect(self.accept)
        root.addWidget(btn_close)


class EmployeesPage(QWidget):
    """Trang quản lý nhân viên: tìm kiếm, thêm mới, thay thế khuôn mặt, xem chi tiết, xóa."""

    route_key = "employees"
    open_kiosk = Signal()

    def __init__(self, controller: AdminController, parent=None):
        super().__init__(parent)
        self.controller = controller
        self._all_employees: List[EmployeeSummary] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)

        header = QLabel("Quản lý nhân viên")
        header.setObjectName("HeadingLabel")
        layout.addWidget(header)

        desc = QLabel("Tra cứu danh sách, đăng ký nhân viên mới, thay thế dữ liệu khuôn mặt và xóa an toàn.")
        desc.setObjectName("MutedLabel")
        layout.addWidget(desc)

        # Toolbar card
        bar = QFrame()
        bar.setObjectName("SurfaceCard")
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(12, 10, 12, 10)
        bar_layout.setSpacing(8)

        self.edt_search = QLineEdit()
        self.edt_search.setPlaceholderText("Tìm theo Mã NV hoặc Họ tên...")
        self.edt_search.textChanged.connect(self._apply_filter)
        bar_layout.addWidget(self.edt_search, 1)

        self.btn_refresh = QPushButton("↻ Tải lại")
        self.btn_refresh.clicked.connect(self.refresh_data)
        self.btn_add = QPushButton("+ Thêm NV")
        self.btn_add.setProperty("variant", "primary")
        self.btn_add.clicked.connect(self._open_add_dialog)
        self.btn_replace = QPushButton("Thay thế ảnh")
        self.btn_replace.clicked.connect(self._open_replace_dialog)
        self.btn_detail = QPushButton("Chi tiết")
        self.btn_detail.clicked.connect(self._open_detail_dialog)
        self.btn_delete = QPushButton("Xóa NV")
        self.btn_delete.clicked.connect(self._delete_selected)

        self.btn_scan = QPushButton("Quét trùng mặt")
        self.btn_scan.setToolTip("Tìm các mã nhân viên khác nhau nhưng cùng một khuôn mặt")
        self.btn_scan.clicked.connect(self._scan_duplicates)

        for b in (
            self.btn_refresh, self.btn_add, self.btn_replace, self.btn_detail, self.btn_scan, self.btn_delete,
        ):
            bar_layout.addWidget(b)
        layout.addWidget(bar)

        # Status row
        status_row = QHBoxLayout()
        self.lbl_status = QLabel("Chưa tải dữ liệu.")
        self.lbl_status.setObjectName("MutedLabel")
        status_row.addWidget(self.lbl_status, 1)
        self.badge_count = StatusBadge("0 nhân viên", level="info")
        status_row.addWidget(self.badge_count)
        layout.addLayout(status_row)

        # Table
        self.table = DataTable(["Mã NV", "Họ và tên", "Số mẫu vector", "Model Version"])
        layout.addWidget(self.table, 1)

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
            self.lbl_status.setText("Hệ thống backend chưa khởi tạo.")
            self.badge_count.set_status("Chờ khởi tạo", "neutral")
            return
        res = self.controller.list_employees()
        if not res.ok:
            self.lbl_status.setText(res.message)
            self.badge_count.set_status("Lỗi Qdrant", "danger")
            self._all_employees = []
            self.table.set_rows([])
            return
        self._all_employees = res.data or []
        self._apply_filter()
        self.lbl_status.setText("Đã đồng bộ danh sách từ Qdrant.")

    def _apply_filter(self) -> None:
        kw = self.edt_search.text().strip().lower()
        filtered = [
            e
            for e in self._all_employees
            if not kw or kw in e.employee_id.lower() or kw in e.full_name.lower()
        ]
        rows = [(e.employee_id, e.full_name, e.sample_count, e.model_version or "—") for e in filtered]
        self.table.set_rows(rows)
        self.badge_count.set_status(f"{len(filtered)} / {len(self._all_employees)} nhân viên", "info")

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
            show_warning(self, "Chưa chọn nhân viên", "Vui lòng chọn một nhân viên trong bảng để thay thế ảnh.")
            return
        dlg = EmployeeFormDialog(
            self.controller,
            mode="replace",
            employee_id=emp.employee_id,
            full_name=emp.full_name,
            parent=self,
        )
        self._run_form(dlg)

    def _open_detail_dialog(self) -> None:
        emp = self._selected_employee()
        if emp is None:
            show_warning(self, "Chưa chọn nhân viên", "Vui lòng chọn một nhân viên để xem chi tiết.")
            return
        res = self.controller.get_employee_detail(emp.employee_id)
        if not res.ok or not res.data:
            show_error(self, "Lỗi truy vấn", res.message or "Không lấy được chi tiết nhân viên.")
            return
        EmployeeDetailDialog(res.data, parent=self).exec()

    def _scan_duplicates(self) -> None:
        if not self.controller.is_initialized:
            show_warning(self, "Chưa sẵn sàng", "Hệ thống backend chưa được khởi tạo.")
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
            show_warning(self, "Chưa chọn nhân viên", "Vui lòng chọn một nhân viên cần xóa.")
            return
        if not show_confirm(
            self,
            "Xác nhận xóa",
            f"Bạn chắc chắn muốn xóa toàn bộ vector và ảnh đăng ký của '{emp.full_name}' ({emp.employee_id})?",
        ):
            return
        res = self.controller.delete_employee(emp.employee_id)
        if res.ok:
            show_info(self, "Đã xóa", res.message or f"Đã xóa nhân viên {emp.employee_id}.")
            self.refresh_data()
        else:
            show_error(self, "Xóa thất bại", res.message or "Không thể xóa nhân viên.")
