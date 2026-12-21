"""Qt runs off-screen in tests (no display needed, also in CI)."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from collections.abc import Iterator
from datetime import UTC

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication

from qrlab_app.display import set_time_zone


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    """Return the one QApplication of the test session."""
    app = QApplication.instance()
    return app if isinstance(app, QApplication) else QApplication([])


@pytest.fixture(autouse=True)
def _no_windows_left() -> Iterator[None]:
    """Delete the windows a test leaves behind.

    Every widget still alive is restyled when a theme is applied, so windows piling up across
    the session made the theme test take minutes.
    """
    yield
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        return
    for widget in app.topLevelWidgets():
        widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture(autouse=True)
def _times_in_utc() -> Iterator[None]:
    """Show times in UTC, so that a test reads the same in every time zone."""
    set_time_zone(UTC)
    yield
    set_time_zone(None)
