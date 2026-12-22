"""Runs as a history in the app (design note 14.6b, step R10).

The analysis list shows names and last runs; an analysis's earlier runs can be opened; two runs
are compared side by side. The example shock lab is run twice, the second time with a deeper
equity fall in its worst shock, so what changed between the runs is known by hand.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from app_helpers import nerd
from qrlab.experiments import run_experiment
from qrlab.experiments.history import RunComparison
from qrlab.experiments.kinds import KINDS
from qrlab_app.compare_widgets import CompareView
from qrlab_app.main_window import MainWindow
from qrlab_app.runs import Outcome
from qrlab_app.viewmodels import (
    AppError,
    ExperimentViewModel,
    HomeViewModel,
    RunChoice,
    SettingsViewModel,
    WorkspaceViewModel,
)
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


def _dialogs(folder: Path) -> Dialogs:
    def choice(prompt: str, options: Sequence[str]) -> str | None:
        return None

    return Dialogs(
        pick_folder=lambda title: folder, ask_text=lambda p: None, ask_choice=choice,
        confirm=lambda q: True, ask_save=lambda q: "discard", inform=lambda m: None,
        open_path=lambda p: None, pick_file=lambda t: None, pick_save_file=lambda t, n: None,
    )  # fmt: skip


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """Make an example workspace whose shock lab ran twice: -30 %, then -40 % in all_together."""
    folder = HomeViewModel(
        WorkspaceViewModel(),
        now=lambda: NOW,
        examples_source=lambda: ROOT,
    ).make_examples(tmp_path, "ws")
    config = folder / "configs" / "example_shock_lab.toml"
    run_experiment(config, kinds=KINDS, overwrite=False)
    text = config.read_text(encoding="utf-8")
    deeper = "all_together = { equity = -0.40,"
    config.write_text(text.replace("all_together = { equity = -0.30,", deeper), encoding="utf-8")
    run_experiment(config, kinds=KINDS, overwrite=True)
    return folder


def _model(folder: Path) -> ExperimentViewModel:
    workspace = WorkspaceViewModel()
    workspace.open(folder)
    model = ExperimentViewModel(workspace, kinds=KINDS, kind_names=["shock_lab"])
    model.refresh()
    return model


# ------------------------------------------------------------------------------ the model
def test_names_runs_and_a_comparison(workspace: Path) -> None:
    model = _model(workspace)
    names = {s.name: s for s in model.summaries()}
    assert sorted(names) == ["example-shock-lab", "example-shock-lab-stress"]
    summary = names["example-shock-lab"]
    assert summary.status == "success"
    assert summary.finished is not None
    assert model.runs() == []  # nothing selected
    model.select(workspace / "configs" / "example_shock_lab.toml")
    latest, earlier = model.runs()
    assert (latest.latest, earlier.latest) == (True, False)
    assert latest.finished > earlier.finished
    found = model.compare(earlier.folder, latest.folder)
    assert found.parameters == (("shocks.all_together.equity", -0.3, -0.4),)
    assert (found.inputs, found.seed, found.code) == ((), None, ())
    worst = {h.en: h for h in found.headlines}["Balanced: worst shock (All together)"]
    assert worst.difference is not None
    assert worst.difference < 0  # a deeper equity fall, a deeper loss
    with pytest.raises(AppError) as error:
        model.compare(earlier.folder, workspace / "nowhere")
    assert "cannot be compared" in error.value.text("en")
    assert model.open_run(earlier.folder).output_dir == earlier.folder


def test_a_config_never_run_or_unreadable(tmp_path: Path) -> None:
    folder = tmp_path / "ws"
    workspace = WorkspaceViewModel()
    workspace.create(folder)
    (folder / "configs" / "broken.toml").write_text("not toml", encoding="utf-8")
    model = ExperimentViewModel(workspace, kinds=KINDS, kind_names=["shock_lab"])
    model.refresh()
    (summary,) = model.summaries()
    assert (summary.name, summary.valid, summary.finished) == ("broken.toml", False, None)


# ------------------------------------------------------------------------------ the screen
def _window(folder: Path) -> MainWindow:
    settings = nerd(SettingsViewModel(Memory(), system_language="en_GB"))
    window = MainWindow(kinds=KINDS, dialogs=_dialogs(folder), settings=settings,
                        now=lambda: NOW, starter=Held())  # fmt: skip
    window.home.open_button.click()
    return window


def test_the_screen_lists_names_and_runs(qapp: QApplication, workspace: Path) -> None:
    window = _window(workspace)
    screen = window.screen_for("shock_lab")
    screen.refresh()
    first = screen.configs.item(0).text().splitlines()
    assert first[0] == "Example shock lab"
    assert first[1].endswith("\N{MIDDLE DOT} success")
    assert "UTC" in screen.configs.item(0).toolTip()
    assert screen.configs.item(0).toolTip().endswith("\nexample_shock_lab.toml")  # 22.12, B6
    screen.configs.itemClicked.emit(screen.configs.item(0))
    assert screen.run_picker.count() == 2
    assert screen.run_picker.itemText(0).startswith("Latest \N{MIDDLE DOT} ")
    assert screen.run_picker.itemText(1).endswith(" \N{MIDDLE DOT} success")
    assert not screen.runs_row.isHidden()
    assert screen.compare_button.isEnabled()
    latest_title = screen.results.title.text()
    # An earlier run opens under a banner; the latest comes back without it.
    screen.run_picker.setCurrentIndex(1)
    assert not screen.earlier_note.isHidden()
    assert screen.earlier_note.text().startswith("This is an earlier run, from ")
    assert screen.results.title.text() == latest_title  # named by its analysis, not its stamp
    screen.run_picker.setCurrentIndex(0)
    assert screen.earlier_note.isHidden()
    assert screen.results.title.text() == latest_title
    # An earlier run deleted since the list was made says so.
    gone = screen.choices[1].folder
    shutil.rmtree(gone)
    screen.run_picker.setCurrentIndex(1)
    assert screen.message.text() == f"No record.json in {gone}: the run did not finish."
    assert screen.earlier_note.isHidden()  # the latest stays shown
    window.close()


def test_compare_two_runs(qapp: QApplication, workspace: Path) -> None:
    window = _window(workspace)
    screen = window.screen_for("shock_lab")
    screen.refresh()
    screen.configs.itemClicked.emit(screen.configs.item(0))
    screen.compare_button.click()
    view = screen.compare_view
    assert view is not None
    assert view.windowTitle() == "Compare two runs"
    assert (view.a.currentIndex(), view.b.currentIndex()) == (1, 0)  # earlier vs latest
    headers = column_headers(view.table)
    assert headers == ["Number", "A", "B", "B \N{MINUS SIGN} A"]
    assert view.table.rowCount() == 2  # each candidate's worst shock
    assert view.sentences.text().startswith("A: The worst shock is All together")
    assert view.parameters.rowCount() == 1
    cells = [view.parameters.item(0, c).text() for c in range(3)]  # type: ignore[union-attr]
    assert cells == ["shocks.all_together.equity", "-0.3", "-0.4"]
    assert view.changed.text() == ""  # only a parameter changed: it is in the table
    # The same run twice: nothing changed.
    view.a.setCurrentIndex(0)
    assert view.changed.text() == (
        "Nothing changed between them: same parameters, data, seed and code."
    )
    assert view.parameters.isHidden()
    window.close()


def test_one_run_cannot_be_compared(qapp: QApplication, workspace: Path) -> None:
    shutil.rmtree(workspace / "results" / ".history")
    window = _window(workspace)
    screen = window.screen_for("shock_lab")
    screen.refresh()
    screen.configs.itemClicked.emit(screen.configs.item(0))
    assert screen.run_picker.count() == 1
    assert not screen.compare_button.isEnabled()
    assert screen.compare_button.toolTip().startswith("There is only one successful run")
    window.close()


def _comparison(**changes: object) -> RunComparison:
    base: dict[str, object] = {
        "a": Path("a"), "b": Path("b"), "a_finished": "", "b_finished": "", "headlines": (),
        "parameters": (), "inputs": (), "seed": None, "code": (), "answers": (None, None),
    }  # fmt: skip
    return RunComparison(**(base | changes))  # type: ignore[arg-type]


def test_what_changed_is_said(qapp: QApplication) -> None:
    choices = [
        RunChoice(Path("b"), "2026-11-19T10:00:00+00:00", "success", latest=True),
        RunChoice(Path("a"), "2026-11-18T10:00:00+00:00", "success", latest=False),
    ]
    seed_only = CompareView(lambda a, b: _comparison(seed=(1, 2)), choices, "it")
    assert seed_only.changed.text().splitlines() == [
        "Seme: 1 \N{RIGHTWARDS ARROW} 2.",
        "È cambiato solo il seme: le differenze sono rumore di simulazione.",
    ]
    assert seed_only.sentences.isHidden()  # no sentence for either run
    data_and_code = CompareView(
        lambda a, b: _comparison(inputs=("returns",), code=("git_commit",), seed=(1, 2)),
        choices,
        "en",
    )
    assert data_and_code.changed.text().splitlines() == [
        "Data changed: returns.",
        "Seed: 1 \N{RIGHTWARDS ARROW} 2.",
        "Code changed: git_commit.",
    ]  # not "only the seed"

    text = CompareView(
        lambda a, b: _comparison(parameters=(("method", "ridge", "lasso"), ("new", None, 1))),
        choices,
        "en",
    )
    cells = [[text.parameters.item(r, c).text() for c in range(3)] for r in range(2)]  # type: ignore[union-attr]
    assert cells == [["method", "ridge", "lasso"], ["new", "\N{EM DASH}", "1"]]

    def refused(a: Path, b: Path) -> RunComparison:
        raise AppError("error.compare", message="a failed run has no results to compare")

    failed = CompareView(refused, choices, "en")
    assert failed.message.text() == (
        "These runs cannot be compared: a failed run has no results to compare"
    )
    assert failed.table.isHidden()


def test_the_runs_are_named_as_on_the_screen(qapp: QApplication) -> None:
    choices = [
        RunChoice(Path("b"), "2026-11-19T10:00:05+00:00", "success", latest=True),
        RunChoice(Path("a"), "2026-11-19T10:00:01+00:00", "success", latest=False),
    ]
    view = CompareView(lambda a, b: _comparison(), choices, "it")
    assert (
        view.b.currentText() == "Ultima \N{MIDDLE DOT} 19/11/2026 10:00:05 \N{MIDDLE DOT} riuscita"
    )
    assert view.a.currentText() == "19/11/2026 10:00:01 \N{MIDDLE DOT} riuscita"


def test_old_cards_are_out_of_sight_at_once(qapp: QApplication, workspace: Path) -> None:
    # Regression: the cards of the run shown before stayed visible until the event loop
    # deleted them, over the new ones (seen when switching runs, design note 14.6b, R10).
    window = _window(workspace)
    screen = window.screen_for("shock_lab")
    screen.refresh()
    screen.configs.itemClicked.emit(screen.configs.item(0))
    before = [screen.results.cards.itemAt(i).widget() for i in range(screen.results.cards.count())]  # type: ignore[union-attr]
    chart = screen.results.main_chart
    screen.run_picker.setCurrentIndex(1)
    assert before
    assert all(card is not None and card.isHidden() for card in before)
    assert chart is None or chart.isHidden()
    window.close()
