"""Dòng nhắc khi môi trường quá tối, quá sáng hoặc ngược sáng."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel


class LightingNotice(QLabel):
    """Luôn giữ chỗ trong bố cục, chỉ hiện khi có điều cần nhắc."""

    def __init__(self, parent=None):
        super().__init__("", parent)
        self.setObjectName("LightingNotice")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(38)
        policy = self.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.setSizePolicy(policy)
        self.setVisible(False)

    def show_message(self, text: str) -> None:
        if text:
            self.setText(text)
        self.setVisible(bool(text))
