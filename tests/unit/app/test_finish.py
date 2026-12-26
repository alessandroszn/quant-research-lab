"""Finish and accessibility (design note 14.6b, step R11).

Type, keyboard, screen readers, notifications and the remembered session.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
from PySide6.QtWidgets import QApplication, QLabel, QSystemTrayIcon

from qrlab.experiments import RunResult
from qrlab.experiments.headlines import Headline
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.labels import Unit
from qrlab_app.chart_widgets import ChartView
from qrlab_app.charts import ChartModel
from qrlab_app.main_window import PAGE_SHORTCUTS, AppShell, MainWindow
from qrlab_app.notify import tray_notifier
from qrlab_app.runs import CANCELLED, DONE, FAILED, Outcome, QueueEntry
from qrlab_app.theme import LIGHT, stylesheet
from qrlab_app.viewmodels import HomeViewModel, SettingsViewModel, WorkspaceViewModel
from qrlab_app.widgets import Dialogs, _card

ROOT = Path(__file__).parents[3]
NOW = datetime(2026, 11, 19, 12, tzinfo=UTC)


class Memory:
    """Settings kept in a dict."""

    def __init__(self, **entries: str) -> None:
        self.entries = dict(entries)

    def get(self, key: str) -> str | None:
        return self.entries.get(key)

    def set(self, key: str, value: str) -> None:
        self.entries[key] = value


class Held:
    """Runs that never end: the queue only holds them."""

    def __call__(self, config: Path) -> Held:
        return self

    def poll(self) -> Outcome | None:
        return None

    def cancel(self) -> None:
        return None


def _dialogs(folder: Path | None = None) -> Dialogs:
    def choice(prompt: str, options: Sequence[str]) -> str | None:
        return None

    return Dialogs(
        pick_folder=lambda title: folder, ask_text=lambda p: None, ask_choice=choice,
        confirm=lambda q: True, ask_save=lambda q: "discard", inform=lambda m: None,
        open_path=lambda p: None, pick_file=lambda t: None, pick_save_file=lambda t, n: None,
    )  # fmt: skip


def _window(
    store: Memory | None = None, notify: object = None, folder: Path | None = None
) -> MainWindow:
    settings = SettingsViewModel(store or Memory(), system_language="en_GB")
    return MainWindow(kinds=KINDS, dialogs=_dialogs(folder), settings=settings,
                      now=lambda: NOW, starter=Held(), notify=notify)  # type: ignore[arg-type]  # fmt: skip


def _examples(tmp_path: Path) -> Path:
    return HomeViewModel(
        WorkspaceViewModel(),
        now=lambda: NOW,
        examples_source=lambda: ROOT,
    ).make_examples(tmp_path, "ws")


# ------------------------------------------------------------------------------ type and focus
def test_larger_numbers_readable_labels_and_a_visible_focus() -> None:
    sheet = stylesheet(LIGHT, 10)
    assert 'QLabel[role="value"] { font-size: 22.0pt;' in sheet  # was 18 pt
    assert f'QLabel[role="card_label"] {{ font-size: 10.0pt; color: {LIGHT.text_secondary}; }}' in (
        sheet
    )  # not the muted grey of captions: 6.3:1 against white instead of 3.5:1
    assert f"QPushButton:focus {{ border: 2px solid {LIGHT.accent}; }}" in sheet
    assert "QTabBar::tab:focus" in sheet


# ------------------------------------------------------------------------------ screen readers
def test_cards_and_charts_have_names(qapp: QApplication) -> None:
    headline = Headline("balanced: chance of the goal", "balanced: probabilità dell'obiettivo",
                        0.5, Unit.PERCENT, "in_sample")  # fmt: skip
    card = _card("future_lab", headline, "it")
    assert card.accessibleName() == "balanced: probabilità dell'obiettivo: 50,0 % (in campione)"
    labels = card.findChildren(QLabel)
    assert labels[0].property("role") == "card_label"
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [2.0, 3.0]}, index=["2026-01-31", "2026-02-28"])
    chart = ChartModel.from_frame(frame)
    assert chart is not None
    assert ChartView(chart, "en").accessibleName() == "Chart: a, b"


# ------------------------------------------------------------------------------ the keyboard
def test_screens_by_number_and_run_with_ctrl_r(qapp: QApplication, tmp_path: Path) -> None:
    folder = _examples(tmp_path)
    window = _window(folder=folder)
    assert len(window.page_shortcuts) == PAGE_SHORTCUTS
    assert window.navigation.item(0).toolTip() == "Ctrl+1"  # Home
    window.page_shortcuts[1].activated.emit()  # the second line: every analysis
    assert window.page_title.text() == "What can I do"
    window.page_shortcuts[2].activated.emit()  # the third section: its first page
    assert window.page_title.text() == "My funds"
    window.next_tab_shortcut.activated.emit()  # Ctrl+PgDown: the next tab
    assert window.page_title.text() == "Report"
    window.previous_tab_shortcut.activated.emit()
    window.previous_tab_shortcut.activated.emit()  # round to the last
    assert window.page_title.text() == "Projections"
    window.page_shortcuts[8].activated.emit()  # Ctrl+9: Settings, at the bottom
    assert window.page_title.text() == "Settings"
    window.page_shortcuts[2].activated.emit()
    window.next_tab_shortcut.activated.emit()
    window.run_current()  # Report has no config selected: nothing happens
    assert window.queue.entries == []
    window.home.open_button.click()
    screen = window.screen_for("shock_lab")
    window.go_to(screen)
    screen.refresh()
    screen.configs.itemClicked.emit(screen.configs.item(0))
    assert screen.run_button.toolTip() == "Run the selected analysis (Ctrl+R)"
    window.run_shortcut.activated.emit()
    assert [e.config.name for e in window.queue.entries] == ["example_shock_lab.toml"]
    window.go_to(window.data)
    window.run_current()  # not an analysis screen: nothing more
    assert len(window.queue.entries) == 1
    window.queue.cancel_all()
    window.tick(window.queue.entries)
    window.close()


# ------------------------------------------------------------------------------ notifications
def _entry(state: str, result: RunResult | None = None) -> QueueEntry:
    return QueueEntry(1, Path("configs/example_a.toml"), "example-a", "backtest", Path("out"),
                      "x", state=state, result=result)  # fmt: skip


def test_a_run_that_ends_in_the_background_is_announced(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: list[tuple[str, str]] = []
    window = _window(notify=lambda title, text: said.append((title, text)))
    succeeded = _entry(DONE, RunResult(Path("out"), {"status": "success"}))
    failed_run = _entry(DONE, RunResult(Path("out"), {"status": "failure"}))
    refused = _entry(FAILED)
    window.tick([succeeded, succeeded, failed_run, refused, _entry(CANCELLED)])
    assert said == [
        ("Quant Research Lab", "example_a has finished."),  # once, though listed twice
        ("Quant Research Lab", "example_a did not succeed: open it to see why."),
        ("Quant Research Lab", "example_a did not succeed: open it to see why."),
    ]  # a cancelled run is not news
    said.clear()
    monkeypatch.setattr(window, "isActiveWindow", lambda: True)
    window.tick([succeeded])
    assert said == []  # the window is in front: the screen already says it
    _window().tick([succeeded])  # no notifier: nothing to call
    window.close()


def test_the_tray_notifier(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    from PySide6.QtGui import QIcon

    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: False))
    assert tray_notifier(QIcon(), qapp) is None
    shown: list[tuple[str, str]] = []
    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: True))
    monkeypatch.setattr(QSystemTrayIcon, "show", lambda self: None)
    monkeypatch.setattr(
        QSystemTrayIcon, "showMessage", lambda self, title, text, kind: shown.append((title, text))
    )
    notify = tray_notifier(QIcon(), qapp)
    assert notify is not None
    notify("Quant Research Lab", "done")
    assert shown == [("Quant Research Lab", "done")]


def test_the_shell_passes_the_notifier_on(qapp: QApplication) -> None:
    def notify(title: str, text: str) -> None:
        return None

    shell = AppShell(kinds=KINDS, dialogs=_dialogs(), settings=SettingsViewModel(
        Memory(), system_language="en_GB"), now=lambda: NOW, starter=Held(), settings_file="m",
        notify=notify)  # fmt: skip
    assert shell.window.notify is notify
    shell.rebuild("it")
    assert shell.window.notify is notify
    shell.window.close()


# ------------------------------------------------------------------------------ remembered
def test_the_last_workspace_reopens_on_the_last_screen(qapp: QApplication, tmp_path: Path) -> None:
    folder = _examples(tmp_path)
    store = Memory(recent_workspaces=json.dumps([str(folder)]))
    first = _window(store)
    first.go_to(first.data)
    assert store.entries["last_screen"] == "nav.data"
    first.close()
    second = _window(store)
    assert second.page_title.text() == "Home"  # nothing is opened before restore_session
    second.restore_session()
    assert second.workspace.root == folder
    assert second.page_title.text() == "Data"
    second.close()


def test_what_is_not_restored(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = _window()
    empty.restore_session()  # no recent workspace
    assert empty.workspace.root is None
    gone = _window(Memory(recent_workspaces=json.dumps([str(tmp_path / "gone")])))
    gone.restore_session()  # its folder was moved or deleted
    assert gone.workspace.root is None
    folder = _examples(tmp_path)
    unknown = _window(Memory(recent_workspaces=json.dumps([str(folder)]), last_screen="nav.x"))
    unknown.restore_session()
    assert unknown.workspace.root == folder
    assert unknown.page_title.text() == "Home"  # a screen this version does not have
    refused = _window(Memory(recent_workspaces=json.dumps([str(folder)])))

    def cannot_open(root: Path) -> Path:
        raise OSError("read-only")

    monkeypatch.setattr(refused.workspace, "open", cannot_open)
    refused.restore_session()
    assert refused.workspace.root is None
    for window in (empty, gone, unknown, refused):
        window.close()
