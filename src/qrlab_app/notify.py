"""A Windows notification when a run ends while the window is behind others (14.6b, R11).

Qt's tray icon shows it; there is no new dependency. Where the system has no tray (a test
session, some Linux desktops) nothing is shown, and the app works as before.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QObject
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QSystemTrayIcon

__all__ = ["Notifier", "tray_notifier"]

Notifier = Callable[[str, str], None]
"""Show a notification: its title and its message."""


def tray_notifier(icon: QIcon, parent: QObject) -> Notifier | None:
    """Return a notifier through the system tray, or ``None`` when the system has no tray."""
    if not QSystemTrayIcon.isSystemTrayAvailable():
        return None
    tray = QSystemTrayIcon(icon, parent)
    tray.show()

    def notify(title: str, message: str) -> None:
        tray.showMessage(title, message, QSystemTrayIcon.MessageIcon.Information)

    return notify
