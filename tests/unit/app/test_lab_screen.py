"""The Lab screen (design notes 14.6 and 14.6b, step R7)."""

from __future__ import annotations

import tomllib
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
import shiboken6
import tomli_w
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QGroupBox, QLineEdit, QTableWidgetItem

from app_helpers import nerd
from qrlab.experiments import run_experiment
from qrlab.experiments.kinds import KINDS
from qrlab_app.block_picker import BlockDialog
from qrlab_app.charts import ChartModel
from qrlab_app.main_window import MainWindow
from qrlab_app.runs import Outcome
from qrlab_app.viewmodels import AppError, HomeViewModel, SettingsViewModel, WorkspaceViewModel
from qrlab_app.widgets import Dialogs
from table_helpers import column_headers

ROOT = Path(__file__).parents[3]
NOW = datetime(2026, 11, 19, 12, tzinfo=UTC)


class Memory:
    """Settings kept in a dict."""

    def __init__(self) -> None:
        self.entries: dict[str, str] = {}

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


class User:
    """Answers the dialogs from preset values."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.texts: list[str | None] = []
        self.choice: str | None = None
        self.save_answer: str | None = "save"

    def dialogs(self) -> Dialogs:
        def choice(prompt: str, options: Sequence[str]) -> str | None:
            return self.choice

        return Dialogs(
            pick_folder=lambda t: self.folder, ask_text=lambda p: self.texts.pop(0),
            ask_choice=choice, confirm=lambda q: True, ask_save=lambda q: self.save_answer,
            inform=lambda m: None, open_path=lambda p: None, pick_file=lambda t: None,
            pick_save_file=lambda t, n: None,
        )  # fmt: skip


def _window(user: User) -> MainWindow:
    settings = nerd(SettingsViewModel(Memory(), system_language="en_GB"))
    window = MainWindow(kinds=KINDS, dialogs=user.dialogs(), settings=settings,
                        now=lambda: NOW, starter=Held())  # fmt: skip
    window.home.open_button.click()
    window.go_to(window.lab)
    return window


def _selected(window: MainWindow) -> str | None:
    """Read the selected project afresh."""
    return window.lab.model.selected


def _examples(tmp_path: Path) -> Path:
    return HomeViewModel(
        WorkspaceViewModel(),
        now=lambda: NOW,
        examples_source=lambda: ROOT,
    ).make_examples(tmp_path, "ws")


def _cell(row: int, column: int, window: MainWindow) -> QTableWidgetItem:
    item = window.lab.weights.item(row, column)
    assert item is not None
    return item


def test_a_typed_weight_redraws_after_its_own_signal(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 2026-12: the weights table is not cleared inside the edited cell's own signal."""
    window = _window(User(_examples(tmp_path)))
    lab = window.lab
    lab.example_button.click()
    drawn: list[None] = []
    render = lab._render

    def counted() -> None:
        drawn.append(None)
        render()

    monkeypatch.setattr(lab, "_render", counted)
    content = lab.model.content()
    assert content is not None
    candidate = next(iter(content["candidates"]))
    block = lab.model.weight_rows()[0]
    cell, total = _cell(0, 0, window), _cell(3, 0, window)
    cell.setText("40")
    cell.setText("50")  # a second edit before the loop turns: still one redraw
    assert shiboken6.isValid(cell)  # the cell outlives its own signal
    assert total.text() == "100 %"  # not redrawn yet
    edited = lab.model.content()
    assert edited is not None
    assert edited["candidates"][candidate][block] == 0.5  # but the edit is in the model
    assert drawn == []
    qapp.processEvents()
    assert drawn == [None]
    assert not shiboken6.isValid(cell)  # redrawn from the model: new items
    assert _cell(3, 0, window).text() == "90 %"
    assert _cell(0, 0, window).text() == "50"


def test_the_example_project_on_the_screen(qapp: QApplication, tmp_path: Path) -> None:
    folder = _examples(tmp_path)
    user = User(folder)
    window = _window(user)
    lab = window.lab
    assert window.page_title.text() == "Compare"
    # The page opens on a project, on its weights while it has no results (design note 22.9).
    assert lab.model.selected is not None
    assert lab.views.currentIndex() == lab.PROJECT_VIEW
    assert lab.tabs.currentIndex() == lab.CANDIDATES_TAB
    lab.example_button.click()
    assert [lab.projects.item(i).text() for i in range(lab.projects.count())] == [
        "Example my portfolio lab",  # the examples' second project (15.2b)
        "Example portfolio lab",
        "Example protection",  # and the third (17.7d)
    ]
    assert lab.model.selected == "example-portfolio-lab"  # the example copied is selected
    assert lab.blocks.chosen() == ["developed_equity", "euro_gov_10y", "euro_cash"]
    us = lab.blocks.items["us_equity"]
    assert [us.text(c) for c in range(3)] == ["US equities", "USD", "1926"]
    assert lab.currency.currentText() == "EUR"
    assert lab.real.isChecked()
    # The candidates: one column each, one row per block, the library's sums below.
    assert lab.weights.columnCount() == 3
    assert lab.weights.rowCount() == 4  # three blocks and the total
    assert _cell(0, 0, window).text() == "60"  # balanced, developed equities
    assert [_cell(3, c, window).text() for c in range(3)] == ["100 %", "100 %", "100 %"]
    _cell(0, 0, window).setText("50")
    qapp.processEvents()  # the table is redrawn after the cell's own signal
    total = _cell(3, 0, window)
    assert total.text() == "90 %"
    assert total.toolTip().startswith("weights must add up to 1")
    _cell(0, 0, window).setText("60")
    qapp.processEvents()
    assert _cell(3, 0, window).toolTip() == ""
    # Every analysis ticked, each with its short form: no shared question in it.
    assert all(tick.isChecked() for tick in lab.ticks.values())
    future = lab.forms["future"]
    assert not future.isHidden()
    asked = {path[1] for path in future.editors}
    assert "paths" in asked
    assert not {"blocks", "candidates", "currency", "weights", "real"} & asked
    edit = future.editors[("parameters", "paths")]
    line = edit if isinstance(edit, QLineEdit) else edit.findChild(QLineEdit)
    assert isinstance(line, QLineEdit)
    line.setText("500")
    line.textEdited.emit("500")
    assert tomllib.loads(lab.model.text)["analyses"]["future"]["paths"] == 500
    assert "paths = 500" in lab.editor.toPlainText()
    # Check, then run all: the nine configs are put in line.
    lab.check_button.click()
    assert lab.message.text() == "The project is valid: 9 analyses to run."
    lab.run_button.click()
    assert lab.message.text() == "9 analyses in line: the comparison appears when they end."
    assert len(window.queue.active()) == 9
    lab.run_button.click()  # already in line: nothing added twice
    assert len(window.queue.active()) == 9
    # The runs end (here run directly); the comparison appears as cards per question.
    for config in sorted(lab.configs):
        run_experiment(config, kinds=KINDS, overwrite=True)
    window.queue.cancel_all()
    window.tick(window.queue.entries)
    assert lab.views.currentIndex() == lab.COMPARE_VIEW
    boxes = [lab.compare_area.itemAt(i).widget() for i in range(lab.compare_area.count())]  # type: ignore[union-attr]
    titles = [b.title() for b in boxes if isinstance(b, QGroupBox)]
    assert titles[0] == "How would they have done in the past?"
    assert len(titles) == 5
    assert lab.chart is not None
    assert lab.chart.chart.columns == ("Balanced", "Growth", "Cautious")  # real paths, by name
    assert lab.details.isHidden()
    lab.details_button.click()
    assert lab.details.rowCount() > 0
    window.close()
    # Another window opens the page on the short answers: the project has results now.
    again = _window(user)
    assert again.lab.show_project("example-protection")
    again.lab._drawn = None  # as before its first drawing
    again.lab.show_project("example-portfolio-lab")
    again.lab._drawn = None
    again.lab.shown()
    assert again.lab.views.currentIndex() == again.lab.BRIEF_VIEW
    again.close()


def test_editing_and_the_guards(qapp: QApplication, tmp_path: Path) -> None:
    folder = _examples(tmp_path)
    user = User(folder)
    window = _window(user)
    lab = window.lab
    user.texts = ["mine"]
    lab.new_button.click()
    assert lab.model.selected == "mine"
    assert not any(tick.isChecked() for tick in lab.ticks.values())
    lab.check_button.click()
    assert lab.message.text() == "[analyses] must choose at least one analysis"
    lab.ticks["shocks"].click()
    assert "shocks" in tomllib.loads(lab.model.text)["analyses"]
    lab.ticks["shocks"].click()
    assert "shocks" not in tomllib.loads(lab.model.text)["analyses"]
    lab.blocks.items["us_equity"].setCheckState(0, Qt.CheckState.Checked)
    qapp.processEvents()  # the picker speaks after its own signal
    assert tomllib.loads(lab.model.text)["portfolio"]["blocks"] == [
        "us_equity", "developed_equity", "euro_gov_10y",
    ]  # in the catalogue's order  # fmt: skip
    lab.currency.setCurrentText("USD")
    lab.real.setChecked(False)
    portfolio = tomllib.loads(lab.model.text)["portfolio"]
    assert (portfolio["currency"], portfolio["real"]) == ("USD", False)
    # Candidates: at most six, and removed by name.
    for number in range(5):
        user.texts = [f"c{number}"]
        lab.add_candidate_button.click()
    assert not lab.add_candidate_button.isEnabled()  # six now
    user.choice = "c0"
    lab.remove_candidate_button.click()
    assert "c0" not in tomllib.loads(lab.model.text)["candidates"]
    user.choice = None
    lab.remove_candidate_button.click()  # cancelled
    user.texts = ["bad/name"]
    lab.add_candidate_button.click()
    assert lab.message.text() == "'bad/name' is not a valid file name."
    # Text the tabs cannot show: only the TOML tab stays.
    lab.tabs.setCurrentWidget(lab.editor)
    lab.editor.setPlainText("not toml [")
    lab.tabs.setCurrentIndex(0)
    assert lab.tabs.currentWidget() is lab.editor
    assert not lab.tabs.isTabEnabled(0)
    assert lab.message.text().startswith("The project is not TOML the screen can edit")
    # Unsaved edits: cancel keeps them, discard drops them.
    user.texts = ["second"]
    user.save_answer = None
    lab.new_button.click()  # cancelled at the question
    assert lab.model.selected == "mine"
    user.save_answer = "discard"
    user.texts = ["second"]
    lab.new_button.click()
    assert lab.model.selected == "second"
    user.texts = [None]
    lab.new_button.click()  # no name: nothing
    user.texts = ["copy"]
    lab.duplicate_button.click()
    assert lab.model.selected == "copy"
    user.texts = [None]
    lab.duplicate_button.click()
    rows = {lab.projects.item(r).text(): r for r in range(lab.projects.count())}
    lab.projects.itemClicked.emit(lab.projects.item(rows["Copy"]))  # already selected: nothing
    lab.model.set_text(lab.model.text + "\n")
    user.save_answer = "save"
    lab.projects.itemClicked.emit(lab.projects.item(rows["Mine"]))  # the edit is saved first
    assert lab.model.selected == "mine"
    user.texts = ["second"]
    lab.new_button.click()
    assert lab.message.text() == "second.qrlab already exists."
    lab.save_button.click()
    lab.model.set_text(lab.model.text.replace("format = 1", "format = 99"))
    lab.run_button.click()
    assert "update the program" in lab.message.text()
    lab.example_button.click()
    window.lab.model.set_text(window.lab.model.text + "# not saved\n")
    window.workspace_opened()  # another workspace: Home shows the project saved last, as saved
    assert _selected(window) == window.lab.model.latest()
    assert not window.lab.model.dirty
    window.close()


def test_the_screen_without_a_workspace(qapp: QApplication, tmp_path: Path) -> None:
    user = User(tmp_path)
    settings = nerd(SettingsViewModel(Memory(), system_language="en_GB"))
    window = MainWindow(kinds=KINDS, dialogs=user.dialogs(), settings=settings,
                        now=lambda: NOW, starter=Held())  # fmt: skip
    window.lab.refresh()
    assert window.lab.message.text() == "Open a working folder first (Home)."
    assert not window.lab.new_button.isEnabled()
    window.close()


def test_more_guards(qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _examples(tmp_path)
    user = User(folder)
    window = _window(user)
    lab = window.lab
    user.texts = ["mine"]
    lab.new_button.click()
    user.texts = [None]
    lab.add_candidate_button.click()  # no name: nothing
    lab.model.set_text(lab.model.text + "\n")
    user.save_answer = None
    lab.example_button.click()  # unsaved edits, cancelled: the example is not opened
    assert lab.model.selected == "mine"
    # A table the short form cannot show: the form stays empty and says why.
    lab.tabs.setCurrentWidget(lab.editor)
    lab.editor.setPlainText(lab.model.text + "\n[analyses.shocks]\nmystery = 1\n")
    lab.tabs.setCurrentIndex(0)
    assert lab.forms["shocks"].model is None
    assert "mystery" in lab.message.text()
    # A history without a chart to draw still shows its cards.
    user.save_answer = "discard"
    lab.example_button.click()
    monkeypatch.setattr(ChartModel, "from_frame", staticmethod(lambda frame: None))
    for config in lab.model.run_all():
        run_experiment(config, kinds=KINDS, overwrite=True)
    lab.configs = set(lab.model.run_all())
    lab.queue_changed([])  # nothing of ours ended: nothing redrawn
    lab._show_comparison()
    assert lab.chart is None
    assert lab.compare_area.count() == 5
    window.close()


def _report_run(workspace: Path) -> None:
    """Run the example report with its blocks file into ``results/my-report``."""
    example = ROOT / "configs" / "experiments" / "example_portfolio_report_blocks.toml"
    raw = tomllib.loads(example.read_text(encoding="utf-8"))

    def absolute(value: object) -> object:
        if isinstance(value, dict):
            return {k: absolute(v) for k, v in value.items()}
        return (example.parent / str(value)).resolve().as_posix()

    raw["inputs"] = {k: absolute(v) for k, v in raw["inputs"].items()}
    raw["output"] = {"directory": (workspace / "results" / "my-report").as_posix()}
    config = workspace / "my-report.toml"
    config.write_text(tomli_w.dumps(raw), encoding="utf-8")
    assert run_experiment(config, kinds=KINDS, overwrite=False).succeeded


def test_adding_your_portfolio_on_the_screen(qapp: QApplication, tmp_path: Path) -> None:
    folder = _examples(tmp_path)
    user = User(folder)
    window = _window(user)
    lab = window.lab
    lab.example_button.click()
    lab.add_portfolio_button.click()  # no report with blocks yet: it says what to do
    assert lab.message.text().startswith("No portfolio report with building blocks yet")
    _report_run(folder)
    user.choice = None
    lab.add_portfolio_button.click()  # the choice cancelled: nothing added
    assert lab.weights.columnCount() == 3
    user.choice, user.texts = "my-report", ["mine"]
    lab.add_portfolio_button.click()
    assert lab.weights.columnCount() == 4
    assert column_headers(lab.weights)[3] == "Mine\nyour portfolio on 2026-03-31"
    portfolio = _cell(0, 3, window)
    assert not portfolio.flags() & Qt.ItemFlag.ItemIsEditable  # the report's weights
    assert _cell(0, 0, window).flags() & Qt.ItemFlag.ItemIsEditable  # a typed candidate
    before = portfolio.text()
    portfolio.setText("1")  # set by code, not typed: the model refuses it and says why
    assert lab.message.text().startswith("The weights of mine come from a portfolio report")
    qapp.processEvents()  # redrawn after the cell's own signal: the report's weight is back
    assert _cell(0, 3, window).text() == before
    user.choice, user.texts = "my-report", ["balanced"]
    lab.add_portfolio_button.click()
    assert "already a candidate" in lab.message.text()
    user.choice, user.texts = "my-report", [None]
    lab.add_portfolio_button.click()  # the name cancelled: nothing added
    assert lab.weights.columnCount() == 4


def test_adding_your_portfolio_with_no_workspace(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = _window(User(_examples(tmp_path)))
    lab = window.lab

    def closed() -> list[str]:
        raise AppError("screen.no_workspace")

    monkeypatch.setattr(lab.model, "portfolio_runs", closed)
    lab._add_portfolio()
    assert lab.message.text() == AppError("screen.no_workspace").text("en")


def test_the_euro_before_1999_on_the_portfolio_tab(qapp: QApplication, tmp_path: Path) -> None:
    """Design note 22.16: one drop-down with a sentence; "none" leaves no trace in the file."""
    window = _window(User(_examples(tmp_path)))
    lab = window.lab
    lab.example_button.click()
    box = lab.euro_history
    assert [box.itemData(i) for i in range(box.count())] == ["none", "ecu", "mark", "lira"]
    assert box.currentData() == "none"
    assert "did not exist before 1999" in lab.euro_help.text()
    before = lab.model.content()
    assert before is not None
    box.setCurrentIndex(3)
    box.activated.emit(3)
    qapp.processEvents()
    content = lab.model.content()
    assert content is not None
    assert content["portfolio"]["euro_before_1999"] == "lira"
    assert content["project"]["format"] == 4
    assert box.currentData() == "lira"
    assert "lire and Italian prices" in lab.euro_help.text()
    parameters = lab.model.analysis_form("history").to_config()["parameters"]
    assert isinstance(parameters, dict)
    assert parameters["euro_before_1999"] == "lira"
    lab.model.apply_form("history", lab.model.analysis_form("history"))
    saved = lab.model.content()
    assert saved is not None
    assert "euro_before_1999" not in saved["analyses"]["history"]  # the project's own key
    box.setCurrentIndex(0)
    box.activated.emit(0)
    qapp.processEvents()
    after = lab.model.content()
    assert after is not None
    assert after["portfolio"] == before["portfolio"]


def test_the_easy_version_offers_the_short_list(qapp: QApplication, tmp_path: Path) -> None:
    window = _window(User(_examples(tmp_path)))
    seen = []
    for version in ("nerd", "simple"):
        window.show_version(version)
        seen.append(window.try_page.everything)
    assert seen == [True, False]
    easy = BlockDialog("en", ["us_equity"], None, easy=True).picker
    every = BlockDialog("en", ["us_equity"], None).picker
    assert "us_momentum" not in easy.items
    assert "us_momentum" in every.items
    assert set(easy.items) < set(every.items)
