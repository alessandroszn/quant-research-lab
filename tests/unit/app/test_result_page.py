"""The results page of design note 22.22: chart first, bars, failures; and the folding menu."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from app_helpers import FakeUser, MemoryStore, make_window
from qrlab.experiments.failures import HELPS
from qrlab.experiments.headlines import Headline, bar_plan
from qrlab.experiments.labels import Unit
from qrlab.experiments.ledger import read_ledger
from qrlab_app.bar_widgets import BarView
from qrlab_app.charts import BarModel
from qrlab_app.main_window import MainWindow
from qrlab_app.runs import CANCELLED
from qrlab_app.strings import tr
from qrlab_app.viewmodels import HomeViewModel, ResultView, SettingsViewModel, WorkspaceViewModel
from qrlab_app.widgets import ResultsPanel

ROOT = Path(__file__).parents[3]
NOW = datetime(2026, 12, 31, tzinfo=UTC)


def _shocks() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "candidate": ["one", "two", "one", "two"],
            "shock": ["mild", "mild", "hard", "hard"],
            "nominal_return": [-0.05, 0.02, -0.18, -0.09],
        }
    )


def _view(frame: pd.DataFrame | None, *, cards: int = 2, error: str | None = None) -> ResultView:
    numbers = tuple(
        Headline(f"number {i}", f"numero {i}", 0.1 * i, Unit.PERCENT, "in_sample")
        for i in range(cards)
    )
    return ResultView(
        output_dir=Path("results/lab/demo"), status="failed" if error else "success", error=error,
        tables=(), scalars=(), figures=(), report=None, kind="shock_lab", headlines=numbers,
        bars=None if frame is None else bar_plan("shock_lab", frame),
    )  # fmt: skip


# ------------------------------------------------------------------------------ bars
def test_the_worst_shock_comes_first() -> None:
    plan = bar_plan("shock_lab", _shocks())
    assert plan is not None
    bars = BarModel.for_plan("shock_lab", plan, 0, "en")
    assert bars.rows == ("Hard", "Mild")  # -18 % before -5 %
    assert bars.series == {"One": (-0.18, -0.05), "Two": (-0.09, 0.02)}
    assert bars.reference is None
    assert bars.value_text(-0.18, "it") == "-18,0 %"
    assert bars.table_text().splitlines() == ["\tOne\tTwo", "Hard\t-0.18\t-0.09",
                                              "Mild\t-0.05\t0.02"]  # fmt: skip
    assert BarModel.pages("shock_lab", plan, "en") == ()


def test_a_missing_cell_is_no_bar(qapp: QApplication) -> None:
    plan = bar_plan("shock_lab", _shocks().iloc[:3])  # the second portfolio has no hard shock
    assert plan is not None
    view = BarView("shock_lab", plan, "en")
    view.draw()
    view.draw()  # once
    assert [t.get_text() for t in view.axes.texts] == ["-18.0%", "-5.0%", "2.0%"]
    low, high = view.axes.get_xlim()
    assert low < -0.18
    assert high > 0.02
    assert view.pages.isHidden()
    view.copy_data()
    assert QApplication.clipboard().text() == view.bars.table_text()


def test_the_bands_have_their_promise_and_their_pages(qapp: QApplication) -> None:
    frame = pd.DataFrame(
        {
            "method": ["estimated", "typed"] * 2,
            "horizon_years": [1, 1, 1, 1],
            "band": [50.0, 50.0, 90.0, 90.0],
            "nominal": [0.5, 0.5, 0.9, 0.9],
            "observed": [0.45, 0.47, 0.79, 0.88],
        }
    )
    plan = bar_plan("model_check", frame)
    assert plan is not None
    view = BarView("model_check", plan, "it")
    assert view.bars.reference is not None
    assert view.bars.reference[1] == 0.9
    assert next(iter(view.bars.series.values())) == (0.79, 0.88)
    assert view.pages.count() == 2
    view.draw()
    assert view.axes.get_xlim()[0] == 0.0  # bars start at zero
    view.pages.setCurrentIndex(0)
    assert view.bars.reference[1] == 0.5
    assert [t.get_text() for t in view.axes.texts] == ["45,0 %", "47,0 %"]
    legend = [t.get_text() for t in view.figure.legends[0].get_texts()]
    assert legend[-1].endswith("50,0 %")  # the promise, after the bars
    assert len(view.figure.legends) == 1


def test_bars_that_are_all_zero(qapp: QApplication) -> None:
    frame = pd.DataFrame({"asset": ["a"], "weight": [0.0], "volatility_share": [0.0]})
    plan = bar_plan("optimisation", frame)
    assert plan is not None
    view = BarView("optimisation", plan, "en")
    view.draw()
    assert view.axes.get_xlim() == (0.0, 1.0)


# ------------------------------------------------------------------------------ the page
def _beside(panel: ResultsPanel) -> bool:
    return panel.beside


def test_the_cards_stand_beside_the_chart_when_there_is_room(qapp: QApplication) -> None:
    panel = ResultsPanel("en", lambda path: None)
    panel.resize(1200, 700)
    panel.show()
    panel.show_result(_view(_shocks(), cards=6))
    qapp.processEvents()
    assert isinstance(panel.main_chart, BarView)
    assert _beside(panel)
    assert panel.cards_box.x() > panel.chart_box.x() + panel.chart_box.width() - 1
    assert panel.cards_box.y() == panel.chart_box.y()
    panel.resize(700, 700)
    qapp.processEvents()
    assert not _beside(panel)
    assert panel.chart_box.y() > panel.cards_box.y()
    assert panel.cards.count() == 6  # the same cards, placed again
    panel.resize(1200, 700)
    qapp.processEvents()
    assert _beside(panel)
    panel.show_result(_view(None))  # no chart: the cards keep the whole width
    assert not _beside(panel)
    assert panel.chart_box.isHidden()
    panel.close()


def test_a_failed_run_says_why_and_what_helps(qapp: QApplication) -> None:
    panel = ResultsPanel("it", lambda path: None)
    asked: list[str] = []
    panel.failure.act = asked.append
    reason = "ValidationError: missing source data ['eurofxref-hist']"
    panel.show_result(replace(_view(None, cards=0, error=reason)))
    assert not panel.failure.isHidden()
    words = " ".join(x.text() for x in panel.failure.findChildren(QLabel))
    assert reason in words
    assert "Scaricalo nella pagina Dati" in words
    assert panel.failure.button.text() == "Apri Dati"
    panel.failure.button.click()
    assert asked == ["data"]
    panel.show_result(_view(_shocks()))
    assert panel.failure.isHidden()
    for language in ("en", "it"):
        for name in HELPS:
            assert tr(f"failure.{name}", language)
            assert tr(f"failure.{name}.button", language)


# ------------------------------------------------------------------------------ in the window
@pytest.fixture
def window(qapp: QApplication, tmp_path: Path) -> Iterator[MainWindow]:
    home = HomeViewModel(WorkspaceViewModel(), now=lambda: NOW, examples_source=lambda: ROOT)
    folder = home.make_examples(tmp_path, "ws")
    made = make_window(FakeUser(folder), SettingsViewModel(MemoryStore(), system_language="en_GB"))
    assert made.home.open_folder(folder)
    yield made
    for entry in made.queue.active():
        made.queue.cancel(entry)
        assert entry.state == CANCELLED
    made.close()


def test_a_damaged_ledger_is_said_and_repaired(window: MainWindow) -> None:
    window.go_to_key("nav.shocks")
    screen = window.screen_for("shock_lab")
    path = screen.model.selected
    assert path is not None
    from qrlab.experiments import load_config

    folder = load_config(path).output_dir.parent
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "trials.jsonl").write_bytes(b'{"name": "x", "conf\n')
    screen._run()
    for _ in range(20):
        window.tick(window.queue.step())
        if not window.queue.active():
            break
    note = screen.results.failure
    assert not note.isHidden()
    assert note.help == "ledger"
    assert "line 1 cannot be read" in note.reason.text()
    note.button.click()
    assert note.isHidden()
    assert "trials.damaged-1.jsonl" in screen.message.text()
    assert read_ledger(folder) == []
    note.act("ledger")  # nothing left to repair
    assert "nothing to repair" in screen.message.text()
    note.act("settings")
    assert screen.views.currentIndex() == screen.SETTINGS_VIEW
    assert screen.runs_row.isHidden()  # the runs go with the results
    note.act("data")
    assert window.page_keys[window.stack.currentIndex()] == "nav.data"


# ------------------------------------------------------------------------------ the menu
def _hidden(window: MainWindow) -> set[int]:
    return {row.section for n, row in enumerate(window.rows) if window.navigation.isRowHidden(n)}


def _click(window: MainWindow, section: int) -> None:
    number = next(n for n, r in enumerate(window.rows) if r.section == section and not r.pages)
    where = window.navigation.visualItemRect(window.navigation.item(number)).center()
    QTest.mouseClick(
        window.navigation.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(where.x(), where.y())
    )


def test_a_section_folds_and_the_page_shown_stays_in_sight(window: MainWindow) -> None:
    window.resize(1300, 1200)
    window.show()
    QApplication.processEvents()
    assert not window.cramped
    assert _hidden(window) == set()
    _click(window, 4)  # Past, future, crises
    assert _hidden(window) == {4}
    _click(window, 4)
    assert _hidden(window) == set()
    _click(window, 4)
    window.go_to_key("nav.future")  # a page of a folded section opens it
    assert _hidden(window) == set()


def test_in_a_low_window_only_the_current_section_is_open(window: MainWindow) -> None:
    window.resize(1280, 560)
    window.show()
    window.go_to_key("nav.future")
    QApplication.processEvents()
    assert window.cramped
    assert _hidden(window) == {2, 3, 5, 6}
    _click(window, 6)  # one more at a time
    assert _hidden(window) == {2, 3, 5}
    _click(window, 2)
    assert _hidden(window) == {3, 5, 6}
    _click(window, 2)
    assert _hidden(window) == {2, 3, 5, 6}
    window.go_to_key("nav.data")
    assert _hidden(window) == {2, 3, 4, 5}
    window.go_to_key("nav.home")  # a line of its own, never folded
    assert _hidden(window) == {2, 3, 4, 5, 6}
