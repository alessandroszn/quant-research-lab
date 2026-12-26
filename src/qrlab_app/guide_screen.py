"""*How it works*: the parts of the app in plain words, each with a way to it (note 22.15)."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from qrlab_app.controls import PageArea
from qrlab_app.strings import tr

__all__ = ["GUIDE", "GuideScreen"]

GUIDE: tuple[tuple[str, str], ...] = (
    ("folder", "nav.home"),
    ("funds", "nav.portfolios"),
    ("try", "nav.try"),
    ("project", "nav.compare"),
    ("report", "nav.portfolio"),
    ("data", "nav.data"),
    ("versions", "nav.settings"),
    ("trust", "nav.compare"),
)
"""What the page explains, in order, and the page its button leads to (none: no button)."""


class GuideScreen(QWidget):
    """One card for each part of the app: what it is, and the button that opens it."""

    def __init__(self, language: str, go_to_key: Callable[[str], None]) -> None:
        """Build the page; ``go_to_key`` shows another page."""
        super().__init__()
        self.buttons: dict[str, QPushButton] = {}
        content = QWidget()
        grid = QGridLayout(content)
        grid.setContentsMargins(4, 0, 12, 8)
        grid.setSpacing(14)
        for position, (part, key) in enumerate(GUIDE):
            card = QFrame()
            card.setProperty("role", "card")
            inner = QVBoxLayout(card)
            inner.setContentsMargins(18, 14, 18, 16)
            inner.setSpacing(8)
            title = QLabel(tr(f"guide.{part}", language))
            title.setProperty("role", "tile_title")
            text = QLabel(tr(f"guide.{part}_text", language))
            text.setWordWrap(True)
            inner.addWidget(title)
            inner.addWidget(text)
            inner.addStretch(1)
            if key:
                button = QPushButton(tr("guide.go", language, page=tr(key, language)))
                button.clicked.connect(lambda _=False, k=key: go_to_key(k))
                self.buttons[part] = button
                inner.addWidget(button, alignment=Qt.AlignmentFlag.AlignLeft)
            grid.addWidget(card, position // 2, position % 2)
        grid.setRowStretch(len(GUIDE) // 2 + 1, 1)
        area = PageArea(content)
        area.setFrameShape(QFrame.Shape.NoFrame)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(area)
