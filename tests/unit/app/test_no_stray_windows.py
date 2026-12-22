"""No part of a page is ever shown on its own (step 22.15).

A widget made visible before it has a parent is a window of its own: Windows opens it on the
desktop and closes it as soon as the page takes it, so every click flashed small windows.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QApplication, QLabel, QTabBar, QWidget

from app_helpers import FakeUser, make_settings, make_window
from qrlab_app.chart_widgets import ChartView
from qrlab_app.charts import ChartModel
from qrlab_app.controls import show_when
from qrlab_app.main_window import ALL_PAGES
from qrlab_app.viewmodels import HomeViewModel, WorkspaceViewModel

ROOT = Path(__file__).parents[3]
NOW = datetime(2026, 11, 12, tzinfo=UTC)


class _Windows(QObject):
    """Writes down every widget shown as a window of its own."""

    def __init__(self) -> None:
        super().__init__()
        self.shown: list[str] = []

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.Show and isinstance(watched, QWidget) and watched.isWindow():
            self.shown.append(f"{type(watched).__name__} {watched.toolTip()!r}")
        return False


@contextmanager
def _windows(app: QApplication) -> Iterator[list[str]]:
    spy = _Windows()
    app.installEventFilter(spy)
    try:
        yield spy.shown
    finally:
        app.removeEventFilter(spy)


def test_no_page_opens_a_window_of_its_own(qapp: QApplication, tmp_path: Path) -> None:
    folder = HomeViewModel(
        WorkspaceViewModel(), now=lambda: NOW, examples_source=lambda: ROOT
    ).make_examples(tmp_path, "ws")
    window = make_window(FakeUser(tmp_path), make_settings(system="it_IT"))
    window.show()
    with _windows(qapp) as shown:
        assert window.home.open_folder(folder)
        qapp.processEvents()
        found = {"opening": list(shown)} if shown else {}
        for key in ALL_PAGES:
            shown.clear()
            window.go_to_key(key)
            qapp.processEvents()
            page = window.stack.currentWidget()
            assert page is not None
            for tabs in page.findChildren(QTabBar):
                for index in range(tabs.count()):
                    tabs.setCurrentIndex(index)
                    qapp.processEvents()
            if shown:
                found[key] = sorted(set(shown))
    assert found == {}
    window.close()


def test_a_chart_opens_no_window_of_its_own(qapp: QApplication) -> None:
    days = ["2026-01-31", "2026-02-28", "2026-03-31"]
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 1.0, 2.0]}, index=days)
    chart = ChartModel.from_frame(frame)
    assert chart is not None
    with _windows(qapp) as shown:
        view = ChartView(chart, "it")
        plain = ChartView(chart, "it", plain=True)
    assert shown == []
    assert not view.choices.isHidden()  # shown with its page
    assert plain.choices.isHidden()


def test_show_when_waits_for_the_page(qapp: QApplication) -> None:
    alone, hidden = QLabel("a"), QLabel("b")
    show_when(alone, True)
    show_when(hidden, False)
    assert not alone.isVisible()  # no window yet
    page = QWidget()
    alone.setParent(page)
    hidden.setParent(page)
    show_when(alone, True)
    page.show()
    assert alone.isVisible()
    assert not hidden.isVisible()
    show_when(hidden, True)  # inside a page it shows at once
    assert hidden.isVisible()
