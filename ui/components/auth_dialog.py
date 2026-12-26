"""Hộp thoại đặt mật khẩu lần đầu và đăng nhập khu vực quản trị."""

from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout

from application.services.auth_service import AdminAuthService


class AdminAuthDialog(QDialog):
    """Tự chọn chế độ đặt mật khẩu hoặc đăng nhập theo trạng thái của AdminAuthService."""

    def __init__(self, auth: AdminAuthService, parent=None):
        super().__init__(parent)
        self._auth = auth
        self._setup_mode = not auth.is_configured
        self.setWindowTitle("Đặt mật khẩu quản trị" if self._setup_mode else "Đăng nhập quản trị")
        self.setMinimumWidth(360)

        root = QVBoxLayout(self)
        root.setSpacing(10)
        intro = QLabel(
            "Đặt mật khẩu để bảo vệ trang quản trị (ít nhất 6 ký tự)."
            if self._setup_mode
            else "Nhập mật khẩu để vào trang quản trị."
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        self.edt_password = QLineEdit()
        self.edt_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.edt_password.setPlaceholderText("Mật khẩu")
        root.addWidget(self.edt_password)

        self.edt_confirm = QLineEdit()
        self.edt_confirm.setEchoMode(QLineEdit.EchoMode.Password)
        self.edt_confirm.setPlaceholderText("Nhập lại mật khẩu")
        self.edt_confirm.setVisible(self._setup_mode)
        root.addWidget(self.edt_confirm)

        self.lbl_error = QLabel("")
        self.lbl_error.setWordWrap(True)
        self.lbl_error.setStyleSheet("color: #EF4444; background: transparent;")
        root.addWidget(self.lbl_error)

        row = QHBoxLayout()
        row.addStretch(1)
        self.btn_cancel = QPushButton("Hủy")
        self.btn_cancel.setAutoDefault(False)
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_ok = QPushButton("Lưu mật khẩu" if self._setup_mode else "Đăng nhập")
        self.btn_ok.setProperty("variant", "primary")
        self.btn_ok.setDefault(True)
        self.btn_ok.clicked.connect(self.submit)
        row.addWidget(self.btn_cancel)
        row.addWidget(self.btn_ok)
        root.addLayout(row)

    def submit(self) -> None:
        password = self.edt_password.text()
        if self._setup_mode:
            if password != self.edt_confirm.text():
                self.lbl_error.setText("Hai lần nhập mật khẩu không khớp.")
                return
            res = self._auth.set_initial_password(password)
        else:
            res = self._auth.verify(password)
        if res.ok:
            self.accept()
            return
        self.edt_password.clear()
        self.edt_confirm.clear()
        self.edt_password.setFocus()
        self.lbl_error.setText(res.message)
