"""The small window shown at once while the app loads (design note 22.13)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QSplashScreen

from qrlab_app.strings import tr
from qrlab_app.theme import current_palette

__all__ = ["start_window"]

_WIDTH, _HEIGHT, _ICON = 380, 210, 72


def start_window(app: QApplication, icon: Path, language: str) -> QSplashScreen:
    """Return the start window: the icon, the app's name and that it is opening."""
    palette = current_palette(app)
    ratio = app.primaryScreen().devicePixelRatio()
    picture = QPixmap(round(_WIDTH * ratio), round(_HEIGHT * ratio))
    picture.setDevicePixelRatio(ratio)
    picture.fill(QColor(palette.surface))
    painter = QPainter(picture)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    painter.setPen(QColor(palette.border))
    painter.drawRect(0, 0, _WIDTH - 1, _HEIGHT - 1)
    painter.drawPixmap(QRect((_WIDTH - _ICON) // 2, 30, _ICON, _ICON), QPixmap(str(icon)))
    font = QFont(app.font())
    for text, top, size, bold, colour in (
        (tr("app.title", language), 112, 15, True, palette.text),
        (tr("start.opening", language), 150, 10, False, palette.text_secondary),
    ):
        font.setPointSize(size)
        font.setBold(bold)
        painter.setFont(font)
        painter.setPen(QColor(colour))
        painter.drawText(QRect(0, top, _WIDTH, 32), Qt.AlignmentFlag.AlignCenter, text)
    painter.end()
    window = QSplashScreen(picture)
    window.setAccessibleName(tr("start.opening", language))
    return window
