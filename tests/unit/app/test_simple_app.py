"""The two quick pages (design note 22.9), the one mode (22.10), folders and the picker."""

from __future__ import annotations

import shutil
import stat
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication, QLabel

import run_helpers as helpers
from app_helpers import nerd
from qrlab.experiments import run_experiment
from qrlab.experiments.block_groups import block_groups
from qrlab.experiments.downloads import Fetcher
from qrlab.experiments.guided import block_facts
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.lab_projects import read_project
from qrlab_app.block_picker import BlockDialog, BlockPicker
from qrlab_app.main_window import NAVIGATION, MainWindow
from qrlab_app.runs import Outcome, RunStarter
from qrlab_app.simple import SimpleViewModel
from qrlab_app.strings import tr
from qrlab_app.viewmodels import AppError, HomeViewModel, SettingsViewModel, WorkspaceViewModel
from qrlab_app.widgets import Dialogs

ROOT = Path(__file__).parents[3]
NOW = datetime(2026, 11, 19, 12, tzinfo=UTC)


class Memory:
    """Settings kept in memory: none, as a new user finds them."""

    def __init__(self) -> None:
        self.entries: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.entries.get(key)

    def set(self, key: str, value: str) -> None:
        self.entries[key] = value


class User:
    """Answers the dialogs and keeps what was asked and said."""

    def __init__(self, folder: Path | None = None) -> None:
        self.folder = folder
        self.yes = True
        self.texts: list[str | None] = []
        self.save_answer: str | None = "save"
        self.asked: list[str] = []
        self.told: list[str] = []

    def dialogs(self) -> Dialogs:
        def confirm(question: str) -> bool:
            self.asked.append(question)
            return self.yes

        def save(question: str) -> str | None:
            self.asked.append(question)
            return self.save_answer

        def choice(prompt: str, options: Sequence[str]) -> str | None:
            return options[0]

        return Dialogs(
            pick_folder=lambda t: self.folder, ask_text=lambda p: self.texts.pop(0),
            ask_choice=choice, confirm=confirm, ask_save=save, inform=self.told.append,
            open_path=lambda p: None, pick_file=lambda t: None, pick_save_file=lambda t, n: None,
        )  # fmt: skip


def _no_fetcher() -> Fetcher:
    raise AssertionError("no download is started here")


def _window(user: User, *, starter: RunStarter | None = None,
            language: str = "en_GB") -> MainWindow:  # fmt: skip
    store = Memory()
    return MainWindow(
        kinds=KINDS,
        dialogs=user.dialogs(),
        settings=nerd(SettingsViewModel(store, system_language=language)),
        now=lambda: NOW,
        starter=helpers.InlineStarter(KINDS) if starter is None else starter,
        fetcher=_no_fetcher,
    )


@pytest.fixture(scope="module")
def examples(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return the example workspace without projects: synthetic data only."""
    folder = HomeViewModel(
        WorkspaceViewModel(),
        now=lambda: NOW,
        examples_source=lambda: ROOT,
    ).make_examples(tmp_path_factory.mktemp("simple"), "ws")
    shutil.rmtree(folder / "lab")
    (folder / "lab").mkdir()
    return folder


def _copy(source: Path, target: Path) -> Path:
    shutil.copytree(source, target, dirs_exist_ok=True)
    return target


@pytest.fixture
def ws(examples: Path, tmp_path: Path) -> Path:
    return _copy(examples, tmp_path / "ws")


def _finish(window: MainWindow) -> None:
    """Run the queue to its end, as the window's timer would."""
    for _ in range(50):
        if not window.calculator.busy:
            return
        window.tick()
    raise AssertionError("the runs did not end")


@pytest.fixture(scope="module")
def ran(examples: Path, tmp_path_factory: pytest.TempPathFactory, qapp: QApplication) -> Path:
    """Return the workspace after the first steps of a new user: two portfolios, calculated."""
    folder = _copy(examples, tmp_path_factory.mktemp("ran") / "ws")
    window = _window(User())
    assert window.home.open_folder(folder)
    window.try_page.start_buttons[2].click()
    window.try_page.new_actions[1].trigger()
    window.try_page.calculate_button.click()
    _finish(window)
    assert window.calculator.message == ""
    window.close()
    return folder


@pytest.fixture
def ran_ws(ran: Path, tmp_path: Path) -> Path:
    return _copy(ran, tmp_path / "ws")


def _opened(folder: Path, user: User | None = None, **options: str) -> MainWindow:
    window = _window(User() if user is None else user, **options)  # type: ignore[arg-type]
    assert window.home.open_folder(folder)
    window.go_to_key("nav.try")
    return window


def _project(folder: Path) -> Path:
    (path,) = (folder / "lab").glob("*.qrlab")
    return path


def _keys(window: MainWindow) -> list[str]:
    """Return the pages of the side bar, read by clicking: each section's tabs, the footer."""
    keys = []
    for row in range(window.navigation.count()):
        window.navigation.setCurrentRow(row)
        for tab in range(max(window.tabs.count(), 1)):
            if window.tabs.count():
                window.tabs.setCurrentIndex(tab)
            keys.append(window.page_keys[window.stack.currentIndex()])
    for button in window.footer.values():
        button.click()
        keys.append(window.page_keys[window.stack.currentIndex()])
    window.go_to_key("nav.home")
    return keys


def _unsaved(window: MainWindow) -> bool:
    """Read afresh whether the project has edits not saved."""
    return window.lab.model.dirty


def _root(window: MainWindow) -> Path | None:
    """Read the open folder afresh."""
    return window.workspace.root


def _colours(window: MainWindow) -> tuple[int, ...]:
    """Return the colour places of the comparison's lines."""
    chart = window.compare_page.chart
    assert chart is not None
    return tuple(chart.chart.groups)


def _page(window: MainWindow) -> str:
    return window.page_keys[window.stack.currentIndex()]


# ---------------------------------------------------------------------------- one mode
def test_every_page_is_always_there(qapp: QApplication, ws: Path) -> None:
    window = _window(User())
    everything = [key for _, keys in NAVIGATION for key in keys]
    assert _keys(window) == everything  # before a workspace is open, too
    assert window.home.open_folder(ws)
    assert _keys(window) == everything
    assert _page(window) == "nav.home"
    quick = dict(NAVIGATION)["nav.section.try"]
    assert quick == ("nav.try", "nav.compare")  # the quick way in
    window.page_shortcuts[2].activated.emit()  # Ctrl+3: the section, on its page shown last
    assert _page(window) == "nav.compare"
    window.tabs.setCurrentIndex(0)
    assert _page(window) == "nav.try"
    window.close()


def test_the_quick_pages_and_the_lab_share_the_project(qapp: QApplication, ran_ws: Path) -> None:
    project = _project(ran_ws)
    before = project.read_bytes(), project.stat().st_mtime_ns
    window = _opened(ran_ws)
    for _ in range(2):
        window.go_to_key("nav.compare")
        assert window.lab.model.selected == project.stem
        assert window.lab.views.currentIndex() == window.lab.BRIEF_VIEW  # it has results
        window.go_to_key("nav.try")
        assert window.try_page.stack.currentIndex() == 1
    assert (project.read_bytes(), project.stat().st_mtime_ns) == before
    window.close()


def test_a_mode_saved_by_an_earlier_version_changes_nothing(qapp: QApplication, ws: Path) -> None:
    store = Memory()
    store.entries["mode"] = "simple"
    window = MainWindow(
        kinds=KINDS, dialogs=User().dialogs(),
        settings=nerd(SettingsViewModel(store, system_language="en_GB")), now=lambda: NOW,
        starter=helpers.InlineStarter(KINDS),
    )  # fmt: skip
    assert _keys(window) == [key for _, keys in NAVIGATION for key in keys]
    window.close()


def test_the_last_session_comes_back(qapp: QApplication, ran_ws: Path) -> None:
    window = _opened(ran_ws)
    window.go_to_key("nav.data")
    again = MainWindow(
        kinds=KINDS, dialogs=User().dialogs(), settings=window.settings, now=lambda: NOW,
        starter=helpers.InlineStarter(KINDS),
    )  # fmt: skip
    again.start()
    assert _page(again) == "nav.data"
    again.open_project(_project(ran_ws))  # a double click on the file
    assert _page(again) == "nav.compare"
    again.go_to_key("nav.try")
    assert again.simple.portfolio == "Balanced"
    window.close()
    again.close()


# ---------------------------------------------------------------------------- folders
def test_a_folder_inside_a_workspace_opens_it(qapp: QApplication, ws: Path) -> None:
    user = User(ws / "portfolios")
    window = _window(user)
    window.home.open_button.click()
    assert _root(window) == ws
    assert user.asked == []
    assert "portfolios is part of a working folder" in window.home.message.text()
    assert not (ws / "portfolios" / "configs").exists()
    window.close()


def test_another_folder_is_asked_about_and_left_alone(qapp: QApplication, tmp_path: Path) -> None:
    folder = tmp_path / "holiday"
    folder.mkdir()
    user = User(folder)
    user.yes = False
    window = _window(user)
    window.home.open_button.click()
    assert "Make it one?" in user.asked[-1]
    assert _root(window) is None
    assert list(folder.iterdir()) == []
    assert window.home.message.text() == f"{folder} was left as it is."
    user.yes = True
    window.home.open_button.click()
    assert _root(window) == folder
    # From Settings another folder is opened too; refused, it says so below.
    window.go_to_key("nav.settings")
    user.folder, user.yes = tmp_path, False
    window.settings_screen.open_button.click()
    assert window.status.currentMessage() == f"{tmp_path} was left as it is."
    assert _root(window) == folder
    window.close()


def test_stray_folders_are_not_portfolios(qapp: QApplication, ws: Path) -> None:
    window = _opened(ws)
    names = list(window.portfolios.model.refresh())
    for stray in ("configs", "data", "lab"):
        (ws / "portfolios" / stray).mkdir()
    (ws / "portfolios" / "results").mkdir()
    (ws / "portfolios" / "results" / "transactions.csv").write_text("", "utf-8")  # a real one
    assert window.portfolios.model.refresh() == sorted([*names, "results"])
    window.close()


# ---------------------------------------------------------------------------- never empty
def test_every_analysis_page_opens_on_its_last_run(qapp: QApplication, ws: Path) -> None:
    for name in ("example_future_lab.toml", "example_projection.toml"):
        if (ws / "configs" / name).is_file():
            run_experiment(ws / "configs" / name, kinds=KINDS, overwrite=True)
    window = _opened(ws)
    seen = 0
    for screen in window.analysis:
        window.go_to(screen)
        ran = [s for s in screen.model.summaries() if s.finished is not None]
        if ran:
            seen += 1
            assert screen.model.selected == max(ran, key=lambda s: str(s.finished)).path
            assert screen.views.currentIndex() == screen.RESULTS_VIEW
        elif screen.model.entries:
            assert screen.model.selected is not None
            assert screen.message.text() == tr("screen.first_run", "en")
        else:
            assert (screen.pages.currentWidget() is screen.first_step) == (screen.explorer is None)
    assert seen > 0
    window.close()


def test_an_empty_page_offers_its_first_step(qapp: QApplication, tmp_path: Path) -> None:
    folder = tmp_path / "new"
    folder.mkdir()
    user = User()
    window = _opened(folder, user)
    window.go_to_key("nav.portfolios")
    screen = window.portfolios
    assert screen.pages.currentWidget() is screen.first_step
    user.texts = ["a/b"]
    screen.first_step.button.click()
    assert screen.message.text() != ""  # a refused name is said below the first step
    user.texts = ["mine"]
    screen.first_step.button.click()
    assert screen.pages.currentIndex() == 0
    assert screen.model.selected == "mine"
    window.close()


# ---------------------------------------------------------------------------- trying a portfolio
def test_the_first_steps(qapp: QApplication, ws: Path) -> None:
    window = _opened(ws, language="it_IT")
    page = window.try_page
    assert page.stack.currentIndex() == 0
    assert list((ws / "lab").iterdir()) == []  # looking writes nothing
    page.start_buttons[1].click()
    assert page.stack.currentIndex() == 1
    assert _project(ws).stem == "i-miei-portafogli"
    assert window.simple.portfolios() == ["Prudente"]
    assert page.total.text() == "Totale 100 %"
    assert page.note.text() == "Premi Calcola per vedere la risposta."
    assert page.sentence.isHidden()
    assert page.goal_box.isHidden()
    page.question_buttons["goal"].click()
    assert not page.goal_box.isHidden()
    window.close()


def test_weights_that_do_not_add_up_cannot_run(qapp: QApplication, ran_ws: Path) -> None:
    window = _opened(ran_ws)
    page = window.try_page
    assert page.calculate_button.isEnabled()
    row = next(iter(page.rows.values()))
    start = row.percent.value()
    row.slider.setValue(int(start) - 10)
    assert row.percent.value() == start - 10
    assert page.total.text() == "10 points to go to reach 100%"
    assert not page.calculate_button.isEnabled()
    page.show_answers()  # what the timer does when the slider rests
    assert not page.old_note.isHidden()  # the last answer stays, marked as old
    assert page.cards is not None
    row.percent.setValue(start + 2.5)
    assert row.slider.value() == round(start + 2.5)
    assert page.total.text() == "2.5 points too many: the total must be 100%"
    row.percent.setValue(start)
    assert page.total.text() == "Total 100%"
    page.show_answers()
    assert page.old_note.isHidden()  # the same portfolio as calculated
    # Another portfolio that does not add up stops the calculation, by name.
    row.percent.setValue(start + 1)
    page.picker.setCurrentIndex(1)
    page.picker.activated.emit(1)
    page.calculate_button.click()
    assert page.message.text() == (
        "The portfolio Balanced does not add up to 100%: fix it or delete it."
    )
    assert window.queue.entries == []
    window.close()


def test_the_wheel_scrolls_the_page_not_the_weight(qapp: QApplication, ran_ws: Path) -> None:
    window = _opened(ran_ws)
    row = next(iter(window.try_page.rows.values()))
    for part in (row.slider, row.percent, window.try_page.goal_fields["years"]):
        before = part.value()
        turn = QWheelEvent(QPointF(2, 2), QPointF(2, 2), QPoint(0, 0), QPoint(0, 120),
                           Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                           Qt.ScrollPhase.NoScrollPhase, False)  # fmt: skip
        QApplication.sendEvent(part, turn)
        assert part.value() == before
    window.close()


def test_the_four_answers_on_the_page(qapp: QApplication, ran_ws: Path) -> None:
    window = _opened(ran_ws)
    page = window.try_page
    assert page.old_note.isHidden()
    for question, cards in (("past", 3), ("loss", None), ("crash", 4), ("goal", 4)):
        page.question_buttons[question].click()
        assert page.answers is not None
        answer = page.answers[question]
        assert answer.status == "current"
        assert page.sentence.text() == answer.text("en")
        assert page.caution.text() == answer.caution("en") != ""
        assert page.cards is not None
        assert len(page.cards.cards) == (len(answer.numbers) if cards is None else cards)
        for card, number in zip(page.cards.cards, answer.numbers, strict=True):
            labels = [label.text() for label in card.findChildren(QLabel)]
            assert labels == [number.text("en"), number.shown("en"), number.note("en")]
        if question in ("past", "goal"):
            assert page.chart is not None
            assert page.bars is None
            page.chart.draw()
            assert page.chart.choices.isHidden()
        elif answer.bars:
            assert page.bars is not None
            assert [v.text() for v in page.bars.values] == [b.shown("en") for b in answer.bars]
    assert page.period.text().startswith("Calculated from ")
    assert page.notice.text() == "Analytics, not investment advice."
    assert not page.notice.isHidden()
    assert "Portfolios tried here so far: 2." in page.tried.text()
    page.assumptions_button.click()
    assert not page.assumptions.isHidden()
    assert page.assumptions.text() == "\n".join(window.simple.assumptions("en"))
    # All the details: the same run as its own page shows it.
    page.details_button.click()
    assert page.details is not None
    assert page.details.windowTitle().endswith("all the details")
    page.details.close()
    assert page.answers is not None
    shutil.rmtree(window.simple.result_folder(page.answers["goal"]))
    page.details = None
    page.details_button.click()
    assert page.details is None
    assert page.message.text() != ""
    window.close()


def test_the_numbers_are_the_command_lines(
    qapp: QApplication, ran_ws: Path, tmp_path: Path
) -> None:
    """The same project run by the library alone gives the same tables, byte for byte."""
    stem = _project(ran_ws).stem
    page_results = ran_ws / "results" / "lab" / stem
    other = _copy(ran_ws, tmp_path / "other")
    shutil.rmtree(other / "results" / "lab")
    configs = sorted((other / "lab" / stem / "configs").glob("*.toml"))
    assert configs
    compared = 0
    for config in configs:
        run_experiment(config, kinds=KINDS, overwrite=True)
        for table in sorted((other / "results" / "lab" / stem / config.stem).rglob("*.csv")):
            same = page_results / table.relative_to(other / "results" / "lab" / stem)
            assert same.read_bytes() == table.read_bytes(), table.name
            compared += 1
    assert compared >= len(configs)


def test_calculate_runs_only_what_changed(qapp: QApplication, ran_ws: Path) -> None:
    window = _opened(ran_ws)
    page = window.try_page
    page.calculate_button.click()
    assert page.message.text() == "Everything is up to date."
    assert window.queue.entries == []
    page.question_buttons["goal"].click()
    page.goal_fields["monthly"].setValue(600)
    page.show_answers()
    assert page.answers is not None
    assert {q for q, a in page.answers.items() if a.status == "stale"} == {"goal"}
    assert not page.old_note.isHidden()
    page.calculate_button.click()
    assert window.queue.entries
    _finish(window)
    assert page.message.text() == ""
    assert page.old_note.isHidden()
    assert window.simple.goal.monthly == 600
    assert read_project(_project(ran_ws)).name == "my-portfolios"
    window.close()


def test_progress_stop_and_failure(
    qapp: QApplication, ran_ws: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Held:
        def poll(self) -> None:
            return None

        def cancel(self) -> None:
            return None

    window = _opened(ran_ws, starter=lambda config: Held())  # type: ignore[arg-type]
    page = window.try_page
    page.goal_fields["years"].setValue(15)
    page.calculate_button.click()
    count = len(window.queue.entries)
    assert page.message.text() == f"Calculating: 0 of {count} done…"
    assert not page.calculate_button.isEnabled()
    assert not page.stop_button.isHidden()
    # The same runs already in line are followed, not added twice.
    window.calculator.start()
    assert len(window.queue.entries) == count
    page.stop_button.click()
    assert page.message.text() == "Stopped. Press Calculate to go on."
    assert page.calculate_button.isEnabled()
    assert page.stop_button.isHidden()
    window.close()
    # A run that fails says which one, and why.
    failing = _opened(ran_ws)
    monkeypatch.setattr(helpers.InlineHandle, "poll", _failure)
    failing.try_page.calculate_button.click()
    _finish(failing)
    assert (
        "could not be calculated: Refused before running: boom" in failing.try_page.message.text()
    )
    failing.close()


def _failure(self: object) -> Outcome:
    return Outcome(error="boom")


def test_missing_data_offer_a_download(qapp: QApplication, ran_ws: Path) -> None:
    hicp = ran_ws / "data" / "raw" / "ecb" / "hicp_euro_area"
    for stored in hicp.iterdir():  # the store keeps its files read-only
        stored.chmod(stat.S_IWRITE | stat.S_IREAD)
    shutil.rmtree(hicp)
    # Regression (22.12, B11): the page raised while it opened, which Qt used to swallow.
    window = _opened(ran_ws)
    page = window.try_page
    assert page.answers is None
    page.calculate_button.click()
    assert page.message.text().startswith("1 data files are missing.")
    assert page.download_button.text() == "Download them (1)"
    assert not page.download_button.isHidden()
    assert window.queue.entries == []
    window.close()


# ---------------------------------------------------------------------------- portfolios
def test_new_copy_rename_delete(qapp: QApplication, ran_ws: Path) -> None:
    user = User()
    window = _opened(ran_ws, user)
    page, model = window.try_page, window.simple
    assert model.portfolios() == ["Balanced", "Cautious"]
    page.copy_action.trigger()
    assert model.portfolio == "Balanced-2"
    assert page.picker.currentText() == "Balanced 2"
    assert page.picker.currentData() == "Balanced-2"
    user.texts = [" My Mix! "]
    page.rename_button.click()
    assert model.portfolio == "My-Mix"
    user.texts = ["Cautious"]
    page.rename_button.click()
    assert "Cautious" in page.message.text()  # taken
    user.texts = ["€ !"]
    page.rename_button.click()
    assert page.message.text() == AppError("error.bad_name", name="'€ !'").text("en")
    user.texts = [None]
    page.rename_button.click()
    assert model.portfolio == "My-Mix"
    for _ in range(3):
        page.new_actions[3].trigger()
    assert len(model.portfolios()) == 6
    assert not model.has_room
    assert not page.copy_action.isEnabled()
    with pytest.raises(AppError):
        model.copy()
    for _ in range(5):
        page.delete_button.click()
    assert len(model.portfolios()) == 1
    assert not page.delete_button.isEnabled()
    with pytest.raises(AppError, match="only portfolio"):
        model.delete()
    window.close()


def test_blocks_are_added_and_removed(qapp: QApplication, ran_ws: Path) -> None:
    window = _opened(ran_ws)
    page = window.try_page
    page.ask_blocks = lambda present: None  # cancelled
    page.add_button.click()
    rows = list(page.rows)
    page.ask_blocks = lambda present: ["us_equity"]
    page.add_button.click()
    assert list(page.rows) == [*rows, "us_equity"]
    assert page.rows["us_equity"].percent.value() == 0.0
    page.rows["us_equity"].remove.click()
    qapp.processEvents()
    assert list(page.rows) == rows
    window.close()


def test_the_notes_of_the_file(qapp: QApplication, ran_ws: Path) -> None:
    project = _project(ran_ws)
    text = project.read_text("utf-8")
    top = "# my first laboratory\n\n"
    project.write_text(top + text, "utf-8")
    user = User()
    window = _opened(ran_ws, user)
    row = next(iter(window.try_page.rows.values()))
    row.percent.setValue(row.percent.value() - 1)
    assert user.asked == []  # the notes at the top stay
    assert project.read_text("utf-8").startswith(top)
    row.percent.setValue(row.percent.value() + 1)
    window.close()
    # Notes among the values would be lost: asked first, and "no" changes nothing.
    project.write_text(text + "\n# a note at the bottom\n", "utf-8")
    before = project.read_bytes()
    user.yes = False
    window = _opened(ran_ws, user)
    page = window.try_page
    row = next(iter(page.rows.values()))
    shown = row.percent.value()
    row.slider.setValue(0)
    assert "has notes written by hand" in user.asked[-1]
    assert row.percent.value() == shown
    page.goal_fields["years"].setValue(7)
    assert page.goal_fields["years"].value() != 7
    page.copy_action.trigger()
    assert project.read_bytes() == before
    window.close()


def test_a_project_the_page_cannot_edit(qapp: QApplication, ws: Path) -> None:
    (ws / "lab" / "broken.qrlab").write_text("[project\n", "utf-8")
    window = _opened(ws)
    assert window.try_page.stack.currentIndex() == 0
    assert "broken cannot be changed here" in window.try_page.start_message.text()
    assert not window.try_page.start_buttons[0].isEnabled()
    window.go_to_key("nav.compare")
    assert not window.compare_page.note.isHidden()
    window.close()


# ---------------------------------------------------------------------------- comparing
def test_side_by_side(qapp: QApplication, ran_ws: Path) -> None:
    window = _opened(ran_ws)
    window.go_to_key("nav.compare")
    page = window.compare_page
    assert list(page.ticks) == ["Balanced", "Cautious"]
    assert page.note.isHidden()
    assert page.found is not None
    texts = [label.text() for label in page.table_frame.findChildren(QLabel)]
    for row in page.found.rows:
        for cell in row.cells:
            assert cell is not None
            assert cell.shown("en") in texts
    assert page.chart is not None
    assert page.chart.chart.columns == ("Balanced", "Cautious")
    assert _colours(window) == (0, 1)  # each portfolio's own colour
    page.ticks["Balanced"].click()
    qapp.processEvents()
    assert page.found is not None
    assert page.found.names == ("Cautious",)
    assert _colours(window) == (1,)  # the colour goes with the portfolio
    page.ticks["Cautious"].click()  # the last one stays
    qapp.processEvents()
    assert page.ticks["Cautious"].isChecked()
    window.close()


def test_at_most_four_side_by_side(qapp: QApplication, ran_ws: Path) -> None:
    window = _opened(ran_ws)
    for _ in range(3):
        window.simple.copy()
    window.go_to_key("nav.compare")
    page = window.compare_page
    assert sum(t.isChecked() for t in page.ticks.values()) == 4
    assert not page.note.isHidden()  # three are not calculated yet
    assert not page.calculate_button.isHidden()
    fifth = next(n for n, t in page.ticks.items() if not t.isChecked())
    page.ticks[fifth].click()
    qapp.processEvents()
    assert not page.ticks[fifth].isChecked()
    window.close()


def test_nothing_to_compare(qapp: QApplication, ws: Path) -> None:
    window = _opened(ws)
    window.go_to_key("nav.compare")
    page = window.compare_page
    assert page.note.text() == tr("compare.none", "en")
    assert page.calculate_button.isHidden()
    assert page.table_frame.isHidden()
    window.close()


# ---------------------------------------------------------------------------- the picker
@pytest.mark.parametrize("monthly", [True, False])
def test_the_picker_lists_every_block_once(qapp: QApplication, monthly: bool) -> None:
    picker = BlockPicker("en", monthly=monthly)
    listed = [f.id for g in block_groups(monthly=monthly) for f in g.blocks]
    assert sorted(picker.items) == sorted(listed)
    assert len(set(listed)) == len(listed)
    if not monthly:
        assert set(listed) == {f.id for f in block_facts()}


def test_the_search_in_both_languages(qapp: QApplication) -> None:
    italian, english = BlockPicker("it"), BlockPicker("en")
    for picker, text in ((italian, "azioni giappone"), (english, "japan equities")):
        picker.search.setText(text)
        assert picker.shown() == [
            "asia_pacific_equity", "japan_equity", "japan_equity_1975", "jst_equity_jpn",
        ]  # fmt: skip
    english.search.setText("nothing like this")
    assert english.shown() == []
    assert not english.nothing.isHidden()


def test_the_picker_says_what_was_ticked(qapp: QApplication) -> None:
    picker = BlockPicker("en")
    heard: list[list[str]] = []
    picker.changed.connect(lambda: heard.append(picker.chosen()))
    picker.choose(["euro_cash"])
    qapp.processEvents()
    assert heard == []  # choosing from the program is not the user's change
    picker.items["us_equity"].setCheckState(0, Qt.CheckState.Checked)
    qapp.processEvents()
    assert heard == [picker.chosen()]
    assert set(picker.chosen()) == {"us_equity", "euro_cash"}


def test_the_dialog_adds_only_new_blocks(qapp: QApplication) -> None:
    dialog = BlockDialog("en", ["euro_cash"], None)
    assert not dialog.picker.items["euro_cash"].flags() & Qt.ItemFlag.ItemIsUserCheckable
    dialog.picker.items["us_equity"].setCheckState(0, Qt.CheckState.Checked)
    assert dialog.added() == ["us_equity"]


def test_the_view_model_without_a_portfolio(tmp_path: Path, ws: Path) -> None:
    from qrlab_app.lab import LabViewModel

    workspace = WorkspaceViewModel()
    workspace.open(ws)
    model = SimpleViewModel(
        LabViewModel(workspace, examples_source=lambda: ROOT, now=lambda: NOW, fetcher=_no_fetcher)
    )
    assert not model.open()
    assert not model.editable
    assert model.portfolios() == model.compared() == []
    assert model.weights() == {}
    assert model.answers() is None
    assert model.comparison() is None
    assert model.period() is None
    assert model.limiting("en") == []
    assert model.tried() == 0
    assert model.assumptions("en") == ()
    assert model.total() == (None, False)
    with pytest.raises(AppError):
        model.copy()
