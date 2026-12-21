"""Answers easy to find, names in words, one page to compare (design note 22.13, step b)."""

from __future__ import annotations

import re
import tomllib
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest
from PySide6.QtWidgets import QApplication

from app_helpers import FakeUser, make_window
from qrlab.experiments import run_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.lab_projects import read_project, write_project_configs
from qrlab.experiments.labels import Unit
from qrlab.experiments.simple_answers import SimpleComparison, SimpleNumber, SimpleRow
from qrlab.experiments.workspace import list_configs
from qrlab_app.main_window import MainWindow
from qrlab_app.screen_parts import kind_text
from qrlab_app.screens import ExperimentScreen
from qrlab_app.simple_screen import _history_chart
from qrlab_app.starting_words import value_text
from qrlab_app.strings import tr_value
from qrlab_app.viewmodels import HomeViewModel, WorkspaceViewModel

ROOT = Path(__file__).parents[3]
PROJECT = "example-portfolio-lab"


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Make the examples' workspace, with one lab project whose shocks and one history ran."""
    home = HomeViewModel(WorkspaceViewModel(), now=lambda: datetime(2026, 12, 21, tzinfo=UTC),
                         examples_source=lambda: ROOT, screens={})  # fmt: skip
    folder = home.make_examples(tmp_path_factory.mktemp("clear"), "ws")
    for config in (folder / "configs").rglob("*.toml"):  # only the project's own answers
        config.unlink()
    for path in write_project_configs(read_project(folder / "lab" / f"{PROJECT}.qrlab"), folder):
        if path.stem in ("shocks", "history-balanced"):
            run_experiment(path, kinds=KINDS, overwrite=False)
    return folder


def _opened(folder: Path) -> MainWindow:
    window = make_window(FakeUser(folder))
    window.home.open_button.click()
    return window


def _page(window: MainWindow) -> str:
    return window.page_keys[window.stack.currentIndex()]


# --------------------------------------------------------------- C1: answers within reach
def test_a_projects_analyses_are_listed_after_the_workspaces(made: Path) -> None:
    listed = list_configs(made, kinds=KINDS, projects=True)
    assert {e.project for e in listed} == {PROJECT}
    assert all(e.valid for e in listed)
    assert list_configs(made, kinds=KINDS) == []  # as before: only configs/
    shocks = list_configs(made, kinds=KINDS, only=("shock_lab",), projects=True)
    assert [e.path.name for e in shocks] == ["shocks.toml"]


def test_the_page_shows_a_projects_answer_and_leads_to_the_project(
    qapp: QApplication, made: Path
) -> None:
    window = _opened(made)
    window.home.question_buttons[3].click()  # What if markets fall?
    screen = window.stack.currentWidget()
    assert isinstance(screen, ExperimentScreen)
    assert _page(window) == "nav.shocks"
    assert screen.results.output_name() == "shocks"  # its answer, not an empty page
    assert screen.model.project == PROJECT
    current = screen.configs.currentItem()
    assert current is not None
    assert current.text().startswith("Example portfolio lab\n")
    # Shown here, changed there.
    assert not screen.project_row.isHidden()
    assert "Example portfolio lab" in screen.project_note.text()
    assert screen.editor.isReadOnly()
    for button in (screen.save_button, screen.validate_button, screen.run_button):
        assert not button.isEnabled()
    screen.project_button.click()
    assert _page(window) == "nav.compare"
    assert window.lab.model.selected == PROJECT
    assert window.lab.views.currentIndex() == window.lab.PROJECT_VIEW
    window.close()


def test_the_latest_results_open_the_projects_run(qapp: QApplication, made: Path) -> None:
    window = _opened(made)
    window.home.latest.itemClicked.emit(window.home.latest.item(0))
    screen = window.stack.currentWidget()
    assert isinstance(screen, ExperimentScreen)
    assert screen.model.project == PROJECT
    assert screen.results.output_name() in ("shocks", "history-balanced")
    window.close()


def test_how_much_could_i_lose_goes_where_the_answer_is(qapp: QApplication, made: Path) -> None:
    window = _opened(made)
    # No risk report ran, but this project's history did (another project was saved later).
    assert window.home.model.loss_answer() == (PROJECT, "balanced")
    window.home.question_buttons[2].click()
    assert _page(window) == "nav.try"
    assert window.try_page.question == "loss"
    assert window.simple.lab.selected == PROJECT
    assert window.try_page.cards is not None  # its numbers, not a "not run yet"
    window.close()


def test_a_copy_of_a_projects_analysis_reads_the_same_files(qapp: QApplication, made: Path) -> None:
    window = _opened(made)
    window.answer("nav.lab")
    model = window.screen_for("history_lab").model
    source = model.selected
    assert source is not None
    copy = model.duplicate("my-history")
    assert copy == made / "configs" / "my-history.toml"
    assert model.project == ""
    old, new = (tomllib.loads(p.read_text("utf-8"))["inputs"] for p in (source, copy))
    assert old.keys() == new.keys()
    assert len(new) >= 3  # shares, exchange rates, inflation
    for name, path in new.items():
        assert (copy.parent / path).resolve() == (source.parent / old[name]).resolve()
        assert (copy.parent / path).is_file()
    copy.unlink()
    window.close()


# --------------------------------------------------------------- C2: one page to compare
def test_compare_is_one_page_with_three_views(qapp: QApplication, made: Path) -> None:
    window = _opened(made)
    window.go_to_key("nav.compare")
    lab = window.lab
    assert lab.show_project(PROJECT)
    assert [lab.views.tabText(i) for i in range(lab.views.count())] == [
        "In brief", "Every analysis", "The project"
    ]  # fmt: skip
    assert lab.views.widget(lab.BRIEF_VIEW) is window.compare_page
    assert window.compare_page.found is not None
    assert window.compare_page.found.rows
    window.close()


def test_the_tabs_name_the_page_once(qapp: QApplication, made: Path) -> None:
    window = _opened(made)
    window.go_to_key("nav.compare")
    assert window.page_title.isHidden()
    window.go_to_key("nav.data")
    assert not window.page_title.isHidden()
    assert window.tabs.isHidden()
    window.close()


# --------------------------------------------------------------- C3: names in words
def test_activity_names_the_analysis_by_its_page(qapp: QApplication, made: Path) -> None:
    window = _opened(made)
    window.go_to_key("nav.activity")
    table = window.history.table
    kinds = [table.item(row, 2) for row in range(table.rowCount())]
    rows = {cell.text(): cell.toolTip() for cell in kinds if cell is not None}
    assert rows == {"What if": "shock_lab", "The past": "history_lab"}
    window.close()


# --------------------------------------------------------------- C6: a goal that separates
def _comparison(chances: tuple[float, ...], middles: tuple[float, ...]) -> SimpleComparison:
    def number(value: float, unit: Unit) -> SimpleNumber:
        return SimpleNumber("n", "n", value, unit, "", "")

    rows = (
        SimpleRow("goal", 0, tuple(number(c, Unit.PERCENT) for c in chances)),
        SimpleRow("goal", 2, tuple(number(m, Unit.MONEY) for m in middles)),
    )
    return SimpleComparison(tuple("abcd"[: len(chances)]), rows, None, ())


def test_a_goal_everyone_reaches_tells_nothing_apart() -> None:
    # The lowest middle outcome, 105,224.68, to two digits: 110,000.
    flat = _comparison((1.0, 1.0, 1.0), (117_351.48, 168_773.42, 105_224.68))
    assert not flat.goal_tells_apart
    assert flat.goal_that_would == 110_000.0
    # 99.96 % is shown as 100.0 %: on screen it is the same number.
    assert not _comparison((1.0, 0.9996), (2.0, 3.0)).goal_tells_apart
    none = _comparison((0.0, 0.0), (105_224.68, 168_773.42))
    assert none.goal_that_would == 170_000.0  # the highest, for a goal nobody reaches


def test_no_goal_is_offered_without_a_reason() -> None:
    assert _comparison((0.9, 0.7), (1.0, 2.0)).goal_tells_apart
    assert _comparison((0.9, 0.7), (1.0, 2.0)).goal_that_would is None
    same = _comparison((0.5, 0.5), (1.0, 2.0))
    assert not same.goal_tells_apart
    assert same.goal_that_would is None  # equal by chance: neither too high nor too low
    assert _comparison((1.0,), (1.0,)).goal_tells_apart  # one portfolio: nothing to tell apart
    assert _comparison((1.0, 1.0), (float("nan"), 2.0)).goal_that_would is None


def test_the_goal_offered_is_put_in_the_project(
    qapp: QApplication, made: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = _opened(made)
    page = window.compare_page
    goal = window.simple.read_goal()
    if goal is None:  # the example's plan has a shape of its own: use the standard one
        monkeypatch.setattr(window.simple, "read_goal", lambda: window.simple.goal)
        goal = window.simple.goal
    changed: list[object] = []
    monkeypatch.setattr(window.simple, "change_goal", changed.append)
    page.found = _comparison((1.0, 1.0), (800_000.0, 900_000.0))
    page._draw_goal()
    assert not page.goal_note.isHidden()
    assert page.goal_button.text() == "Try a higher goal: 800,000"
    monkeypatch.setattr(page, "refresh", lambda: None)
    page.goal_button.click()
    assert changed == [replace(goal, amount=800_000.0)]
    page.found = _comparison((0.9, 0.7), (800_000.0, 900_000.0))
    page._draw_goal()
    assert page.goal_note.isHidden()
    assert page.goal_button.isHidden()
    window.close()


def test_the_short_chart_draws_every_portfolio(qapp: QApplication) -> None:
    # Only the first two were drawn, and a chart without a list of lines cannot show the others.
    dates = pd.date_range("2020-01-31", periods=3, freq="ME").strftime("%Y-%m-%d")
    frame = pd.DataFrame({n: [1.0, 2.0, 3.0] for n in "abcd"}, index=pd.Index(dates, name="date"))
    chart = _history_chart(frame, ["A", "B", "C", "D"], [0, 1, 2, 3], "en")
    assert chart is not None
    chart.draw()
    assert chart.shown() == ["A", "B", "C", "D"]


def test_every_source_we_download_from_has_a_name() -> None:
    texts = [p.read_text(encoding="utf-8") for p in (ROOT / "src" / "qrlab").rglob("*.py")]
    sources = {s for t in texts for s in re.findall(r'^SOURCE = "(\w+)"', t, re.M)}
    assert len(sources) >= 14
    for language in ("en", "it"):
        assert [s for s in sorted(sources) if tr_value("source", s, language) == s] == []


def test_changes_not_saved_are_asked_about_first(qapp: QApplication, made: Path) -> None:
    window = _opened(made)
    window.answer("nav.lab")
    screen = window.screen_for("history_lab")
    shown = screen.model.selected
    screen.model.select(next(s.path for s in screen.model.summaries() if s.path != shown))
    other = screen.model.selected
    screen.confirm_discard = lambda: False  # type: ignore[method-assign]
    screen.show_newest()
    assert screen.model.selected == other  # the user said no: nothing moved
    window.close()


def test_a_portfolio_no_longer_in_the_project(qapp: QApplication, made: Path) -> None:
    window = _opened(made)
    window.go_to_key("nav.try")
    window.try_page.show_project(PROJECT, "deleted-since")
    assert window.simple.lab.selected == PROJECT
    assert window.simple.portfolio in window.simple.portfolios()
    window.close()


def test_the_page_in_sight_follows_what_ends_or_changes(qapp: QApplication, made: Path) -> None:
    window = _opened(made)
    window.go_to_key("nav.compare")
    drawn: list[str] = []
    window.lab.shown = lambda: drawn.append("lab")  # type: ignore[method-assign]
    window._calculated()
    window.go_to_key("nav.data")
    drawn.clear()
    window._calculated()
    assert drawn == []  # not in sight: drawn when it is shown
    window.data.plain.clear()
    assert window.home.open_folder(made)  # opened again with the data in sight
    window.go_to_key("nav.data")
    assert window.data.plain.topLevelItemCount() > 0
    window.close()


def test_no_goal_no_change(qapp: QApplication, made: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _opened(made)
    changed: list[object] = []
    monkeypatch.setattr(window.simple, "change_goal", changed.append)
    window.compare_page.found = None
    window.compare_page._change_goal()
    monkeypatch.setattr(window.simple, "read_goal", lambda: window.simple.goal)
    monkeypatch.setattr(type(window.simple), "loses_notes", True)
    window.compare_page.found = _comparison((1.0, 1.0), (800_000.0, 900_000.0))
    window.compare_page.confirm = lambda _question: False  # keep the notes in the file
    window.compare_page._change_goal()
    assert changed == []
    window.close()


def test_words_for_what_has_no_page_and_for_starting_values() -> None:
    assert kind_text(None, {}, "it") == ""
    assert kind_text("odd_kind", {}, "it") == "odd_kind"
    assert value_text("capital_gains_tax", 0.26, "it") == "26 %"  # 0.26 x 100
    assert value_text("initial_value", 10_000, "en") == "10,000"
    assert value_text("start", date(2020, 1, 31), "it") == "31/01/2020"
    assert value_text("currency", "EUR", "it") == "EUR"
