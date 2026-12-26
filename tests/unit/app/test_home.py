"""Home, the examples and the empty states (design note 14.6b, step R5)."""

from __future__ import annotations

import shutil
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from qrlab.experiments import run_experiment
from qrlab.experiments.examples import WorkspaceData
from qrlab.experiments.kinds import KINDS
from qrlab_app.examples import examples_source
from qrlab_app.main_window import MainWindow
from qrlab_app.runs import Outcome
from qrlab_app.viewmodels import (
    AppError,
    HomeViewModel,
    SettingsViewModel,
    WorkspaceViewModel,
)
from qrlab_app.widgets import Dialogs

ROOT = Path(__file__).parents[3]
NOW = datetime(2026, 11, 18, 12, tzinfo=UTC)


class Memory:
    """Settings kept in a dict."""

    def __init__(self) -> None:
        self.entries: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.entries.get(key)

    def set(self, key: str, value: str) -> None:
        self.entries[key] = value


class User:
    """Answers the dialogs: the folder to pick, and records what was asked."""

    def __init__(self, folder: Path | None) -> None:
        self.folder = folder

    def dialogs(self) -> Dialogs:
        def choice(prompt: str, options: Sequence[str]) -> str | None:
            return None

        return Dialogs(
            pick_folder=lambda title: self.folder, ask_text=lambda p: None, ask_choice=choice,
            confirm=lambda q: True, ask_save=lambda q: "discard", inform=lambda m: None,
            open_path=lambda p: None, pick_file=lambda t: None, pick_save_file=lambda t, n: None,
        )  # fmt: skip


class Held:
    """Runs that never end: the queue only holds them."""

    def __call__(self, config: Path) -> Held:
        return self

    def poll(self) -> Outcome | None:
        return None

    def cancel(self) -> None:
        return None


def _window(user: User) -> MainWindow:
    settings = SettingsViewModel(Memory(), system_language="en_GB")
    return MainWindow(kinds=KINDS, dialogs=user.dialogs(), settings=settings,
                      now=lambda: NOW, starter=Held())  # fmt: skip


# ------------------------------------------------------------------------------ the source
def test_where_the_examples_are(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert examples_source() == ROOT  # a source checkout: the repository
    bundle = tmp_path / "bundle"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    assert examples_source() is None  # a program without its examples
    (bundle / "examples" / "configs" / "experiments").mkdir(parents=True)
    (bundle / "examples" / "configs" / "experiments" / "example_x.toml").write_text("")
    (bundle / "examples" / "examples" / "data" / "blocks").mkdir(parents=True)
    assert examples_source() == bundle / "examples"


def test_the_spec_ships_the_examples() -> None:
    spec = (ROOT / "packaging" / "qrlab.spec").read_text(encoding="utf-8")
    assert '"examples/configs/experiments"' in spec
    assert '"examples/examples/data"' in spec
    assert '"examples/examples/lab"' in spec


# ------------------------------------------------------------------------------ the model
def _model(workspace: WorkspaceViewModel, source: Path | None = ROOT) -> HomeViewModel:
    return HomeViewModel(workspace, now=lambda: NOW, examples_source=lambda: source)  # fmt: skip


def test_the_home_model(tmp_path: Path) -> None:
    workspace = WorkspaceViewModel()
    model = _model(workspace)
    with pytest.raises(AppError):
        _model(workspace, None).make_examples(tmp_path, "ex")  # no examples here
    folder = model.make_examples(tmp_path, "ex")
    assert (folder / "configs" / "example_future_lab.toml").is_file()
    assert model.make_examples(tmp_path, "ex") == folder  # an existing one is reopened
    (tmp_path / "file").write_text("x")
    with pytest.raises(AppError) as error:
        model.make_examples(tmp_path / "file", "ex")  # a file where the folder should go
    assert "could not be made" in error.value.text("en")
    workspace.open(folder)
    examples = len(list((folder / "configs").glob("example_*.toml")))
    assert model.examples_to_run() == examples
    run_experiment(folder / "configs" / "example_risk_report.toml", kinds=KINDS, overwrite=False)
    assert model.examples_to_run() == examples - 1  # its results are there now
    (folder / "configs" / "example_zz_broken.toml").write_text("not toml", encoding="utf-8")
    assert model.examples_to_run() == examples - 1  # an unreadable config is not counted
    assert model.data().stored  # the synthetic block files


# ------------------------------------------------------------------------------ the screen
def test_home_before_and_after_the_examples(qapp: QApplication, tmp_path: Path) -> None:
    user = User(tmp_path)
    window = _window(user)
    home = window.home
    assert window.page_question.text() == "Your portfolios at a glance, and what to do next."
    assert home.stack.currentIndex() == home.WELCOME  # no folder yet: how to begin
    for button in (home.create_button, home.open_button, home.examples_button):
        assert button.isVisibleTo(home)
    # Open the examples: made in the chosen folder, then opened.
    home.examples_button.click()
    folder = tmp_path / "Quant Research Lab - examples"
    assert window.workspace.root == folder
    assert home.message.text() == (
        f"The examples are in {folder}. Every number in them is synthetic."
    )
    assert home.stack.currentIndex() == home.OPENED
    made = {p.stem for p in (window.workspace.require() / "lab").glob("*.qrlab")}
    listed = [home.projects.itemData(i) for i in range(home.projects.count())]
    assert set(listed) == made  # every project the examples bring
    assert home.projects.currentData() == window.simple.lab.selected
    assert home.title.text() == home.projects.currentText()
    assert home.numbers.isHidden()  # never calculated: no chart, no table
    assert home.note.text().startswith("Some numbers are missing")
    assert home.calculate_button.isVisibleTo(home)
    assert home.run_examples_button.isVisibleTo(home)
    assert home.data_label.text() == (
        "Market data updated today. Analytics, not investment advice."
    )
    # Each action leads to its page.
    for name, page in (("try", "nav.try"), ("funds", "nav.portfolios"), ("crash", "nav.try")):
        home.tiles[name].click()
        assert window.page_keys[window.stack.currentIndex()] == page
    assert window.try_page.question == "crash"
    # Running the examples puts them in line.
    count = len(list((folder / "configs").glob("example_*.toml")))
    home.run_examples_button.click()
    expected = f"{count} examples in line: their results will appear in Activity."
    assert home.message.text() == expected
    assert len(window.queue.active()) == count
    assert window.run_examples() == 0  # already in line: nothing added twice
    window.queue.cancel_all()
    window.tick(window.queue.entries)
    window.close()


def _enter() -> QKeyEvent:
    return QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)


def test_a_run_leads_to_its_page_from_activity(qapp: QApplication, tmp_path: Path) -> None:
    folder = HomeViewModel(
        WorkspaceViewModel(),
        now=lambda: NOW,
        examples_source=lambda: ROOT,
    ).make_examples(tmp_path, "ws")
    run_experiment(folder / "configs" / "example_shock_lab.toml", kinds=KINDS, overwrite=False)
    window = _window(User(folder))
    window.home.open_button.click()
    window.go_to(window.activity)
    page = window.activity
    page.list.keyPressEvent(_enter())  # no line chosen: nothing happens
    assert window.stack.currentWidget() is page
    page.list.choose(0)
    page.list.keyPressEvent(_enter())
    screen = window.screen_for("shock_lab")
    assert window.page_title.text() == "What if"
    assert screen.model.selected == folder / "configs" / "example_shock_lab.toml"
    # A run whose config is gone still opens its screen.
    shutil.move(folder / "configs" / "example_shock_lab.toml", tmp_path / "moved.toml")
    window.go_to(window.activity)
    page.list.doubleClicked.emit(page.runs.index(1))
    assert window.page_title.text() == "What if"
    window.close()


def test_empty_lists_say_what_to_do(qapp: QApplication, tmp_path: Path) -> None:
    window = _window(User(tmp_path / "empty"))
    window.home.create_button.click()
    screen = window.screen_for("future_lab")
    screen.refresh()
    assert screen.first_step.isVisibleTo(screen)
    assert screen.first_step.title.text() == "Nothing here yet."
    options = window.screen_for("options_lab")  # no tab of its own since 22.10c
    options.refresh()
    assert options.first_step.isVisibleTo(options)
    assert options.empty.text().startswith("No configs for this analysis yet")
    window.data.refresh()
    assert window.data.empty.isVisibleTo(window.data)
    window.activity.refresh()
    assert window.activity.empty.isVisibleTo(window.activity)
    window.portfolios.refresh()
    assert window.portfolios.first_step.isVisibleTo(window.portfolios)
    window.close()


def _root(window: MainWindow) -> Path | None:
    """Return the open workspace, read afresh."""
    return window.workspace.root


def test_home_edges(qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    user = User(None)
    window = _window(user)
    home = window.home
    home.examples_button.click()  # no folder chosen: nothing happens
    assert _root(window) is None
    user.folder = tmp_path
    monkeypatch.setattr(home.model, "examples_source", lambda: None)
    home.examples_button.click()
    assert home.message.text() == "This installation has no examples."
    monkeypatch.setattr(home.model, "examples_source", lambda: ROOT)
    home.can_leave = lambda: False  # another screen keeps the window
    home.examples_button.click()
    assert _root(window) is None
    assert home.message.text() == "This installation has no examples."  # unchanged
    home.can_leave = lambda: True
    home.examples_button.click()
    assert _root(window) is not None
    # The newest file's age; without any data, what to do about it.
    monkeypatch.setattr(home.model, "data", lambda: WorkspaceData((("eonia", 2),), (), 1))
    home.refresh()
    assert home.data_label.text().startswith("Market data updated 2 days ago.")
    monkeypatch.setattr(home.model, "data", lambda: WorkspaceData((), ("eonia",), 0))
    home.refresh()
    assert home.data_label.text().startswith("No data for the building blocks here yet")
    window.close()
