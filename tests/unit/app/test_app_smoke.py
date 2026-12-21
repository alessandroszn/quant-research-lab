"""Off-screen smoke test: build the window, visit every screen, run one experiment end to end."""

from __future__ import annotations

import hashlib
import json
import time
import tomllib
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest
from PySide6.QtCore import QCoreApplication, QDate, QModelIndex, QSettings, Qt
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDateEdit,
    QDialog,
    QLabel,
    QLineEdit,
    QTableView,
    QTableWidget,
    QWidget,
)

from qrlab.data.provenance import Provenance
from qrlab.data.store import RawStore
from qrlab.experiments import RunResult
from qrlab.experiments.answers import Answer
from qrlab.experiments.headlines import Headline, chart_plan
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.labels import Unit
from qrlab_app.app import main as app_main
from qrlab_app.controls import TextBox
from qrlab_app.form import FormModel
from qrlab_app.main_window import (
    ALL_PAGES,
    ANALYSIS_SCREENS,
    ICON,
    SECTIONS,
    AppShell,
    MainWindow,
)
from qrlab_app.portfolio_dialogs import InstrumentDialog, TransactionDialog
from qrlab_app.runs import ACTIVE, RUNNING, Outcome, RunStarter
from qrlab_app.screens import ExperimentScreen
from qrlab_app.strings import tr
from qrlab_app.viewmodels import ResultView, SettingsViewModel, TableView, has_comments
from qrlab_app.widgets import Dialogs, FrameModel, QtSettingsStore, ResultsPanel
from run_helpers import InlineStarter
from table_helpers import column_headers

ROOT = Path(__file__).parents[3]
PROJECTION = ROOT / "configs" / "experiments" / "example_projection.toml"


class FakeUser:
    """Answers every dialog from preset values and records what was opened."""

    def __init__(self, folder: Path | None) -> None:
        self.folder = folder
        self.texts: list[str | None] = []
        self.choice: str | None = None
        self.confirm_answer = True
        self.confirmed: list[str] = []
        self.save_answer: str | None = "save"
        self.asked_save: list[str] = []
        self.informed: list[str] = []
        self.opened: list[Path] = []
        self.file: Path | None = None

    def dialogs(self) -> Dialogs:
        def ask_choice(prompt: str, options: Sequence[str]) -> str | None:
            return self.choice

        def confirm(question: str) -> bool:
            self.confirmed.append(question)
            return self.confirm_answer

        def ask_save(question: str) -> str | None:
            self.asked_save.append(question)
            return self.save_answer

        return Dialogs(
            pick_folder=lambda title: self.folder,
            ask_text=lambda prompt: self.texts.pop(0),
            ask_choice=ask_choice,
            confirm=confirm,
            ask_save=ask_save,
            inform=self.informed.append,
            open_path=self.opened.append,
            pick_file=lambda title: self.file,
            pick_save_file=lambda title, name: None if self.folder is None else self.folder / name,
        )


class MemoryStore:
    """Settings kept in a dict."""

    def __init__(self, values: dict[str, str] | None = None) -> None:
        self.entries = dict(values or {})

    def get(self, key: str) -> str | None:
        return self.entries.get(key)

    def set(self, key: str, value: str) -> None:
        self.entries[key] = value


def _workspace(tmp: Path) -> Path:
    root = tmp / "ws"
    (root / "configs").mkdir(parents=True)
    (root / "results").mkdir()  # with configs/, the mark of a workspace
    text = PROJECTION.read_text(encoding="utf-8").replace("paths = 5000", "paths = 50")
    start = text.index('directory = "')
    end = text.index('"', start + len('directory = "'))
    text = text[:start] + 'directory = "../results/projection"' + text[end + 1 :]
    (root / "configs" / "projection.toml").write_text(text, encoding="utf-8")
    content = b"raw"
    RawStore(root / "data").put(
        content,
        Provenance(
            source="ecb",
            dataset="fx",
            url="https://example.org/fx.zip",
            retrieved_at=datetime(2026, 11, 10, tzinfo=UTC),
            sha256=hashlib.sha256(content).hexdigest(),
            size_bytes=len(content),
            terms="t",
        ),
    )
    return root


def _settings(store: MemoryStore | None = None, system: str = "en_GB") -> SettingsViewModel:
    return SettingsViewModel(store if store is not None else MemoryStore(), system_language=system)


def _window(
    user: FakeUser,
    settings: SettingsViewModel | None = None,
    starter: RunStarter | None = None,
) -> MainWindow:
    """Return a window whose runs are done in this process (``run_helpers.InlineStarter``)."""
    return MainWindow(
        kinds=KINDS,
        dialogs=user.dialogs(),
        settings=settings if settings is not None else _settings(),
        now=lambda: datetime(2026, 11, 12, tzinfo=UTC),
        starter=InlineStarter(KINDS) if starter is None else starter,
    )


def _wait(screen: ExperimentScreen) -> None:
    """Let the window's timer run the queue until the screen's run has ended."""
    deadline = time.monotonic() + 120
    while screen.model.status in ACTIVE and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.01)
    assert screen.model.status not in ACTIVE


class HeldHandle:
    """A run that goes on until the test ends it (``outcome``) or it is cancelled."""

    def __init__(self) -> None:
        self.outcome: Outcome | None = None

    def poll(self) -> Outcome | None:
        return self.outcome

    def cancel(self) -> None:
        self.outcome = self.outcome or Outcome(exit_code=-15)


class HeldStarter:
    def __init__(self) -> None:
        self.handles: list[HeldHandle] = []

    def __call__(self, config: Path) -> HeldHandle:
        self.handles.append(HeldHandle())
        return self.handles[-1]


def test_window_screens_and_a_full_run(qapp: QApplication, tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    user = FakeUser(root)
    window = _window(user)
    # Six sections (design note 22.12, option A); Activity and Settings at the bottom.
    sections = [window.navigation.item(r).text() for r in range(window.navigation.count())]
    assert sections == [
        "Home", "My portfolios", "Try and compare", "Past, future, crises",
        "Build and research", "Data",
    ]  # fmt: skip
    assert [b.accessibleName() for b in window.footer.values()] == ["Activity", "Settings"]
    assert len(ALL_PAGES) == 8 + len(ANALYSIS_SCREENS)  # every page is still there
    assert window.page_title.text() == "Home"
    assert window.status_text.text() == "No analysis running."
    window.go_to(window.activity)  # before a workspace: the queue only
    assert window.page_title.text() == "Activity"
    # Before a workspace is open every screen says so.
    portfolio = window.screen_for("portfolio_report")
    projections = window.screen_for("projection")
    backtests = window.screen_for("backtest")
    assert window.screen_for("risk_report") is not window.screen_for("optimisation")
    with pytest.raises(KeyError):
        window.screen_for("nope")
    projections.refresh()
    assert "Open a workspace first" in projections.message.text()
    window.data.refresh()
    window.history.refresh()
    assert "Open a workspace first" in window.history.message.text()

    window.home.open_button.click()
    # Regression (22.12, B7): the folder's name on the pill, the whole path in its tooltip.
    assert window.home.path_label.text() == f"Workspace: {root.name}"
    assert window.home.path_label.toolTip() == str(root)
    assert window.home.path_label.accessibleDescription() == str(root)
    # Every page by a click: its section, then its tab; the tabs are the section's pages.
    for row, (_, keys) in enumerate(SECTIONS):
        window.navigation.setCurrentRow(row)
        assert window.tabs.isHidden() == (len(keys) == 1)
        for tab, key in enumerate(keys):
            if len(keys) > 1:
                window.tabs.setCurrentIndex(tab)
                assert [window.tabs.tabText(i) for i in range(window.tabs.count())] == [
                    tr(k, "en") for k in keys
                ]
            assert window.page_keys[window.stack.currentIndex()] == key
            assert window.navigation.currentRow() == row
            assert window.page_title.text() == tr(key, "en")
            assert window.page_question.text()  # every page says what it is for
    # A section opens on the page shown there last.
    window.go_to_key("nav.check")
    window.go_to(window.home)
    window.navigation.setCurrentRow(3)
    assert window.page_keys[window.stack.currentIndex()] == "nav.check"
    for key, button in window.footer.items():
        button.click()
        assert window.page_keys[window.stack.currentIndex()] == key
        assert button.isChecked()
        assert window.navigation.currentRow() == -1
        assert window.tabs.isHidden()
    assert window.page_row(window.settings_screen) == -1
    with pytest.raises(KeyError):
        window.page_row(QLineEdit())
    assert window.data.table.rowCount() == 1

    # Select, validate and run the projection.
    assert projections.configs.count() == 1
    projections.configs.itemClicked.emit(projections.configs.item(0))
    assert 'kind = "projection"' in projections.editor.toPlainText()
    projections.validate_button.click()
    assert projections.message.text() == "Valid: example-savings-projection (projection)."
    projections.save_button.click()
    projections.run_button.click()
    assert not projections.run_button.isEnabled()  # in the queue
    assert projections.cancel_button.isEnabled()
    _wait(projections)
    assert projections.model.status == "done"
    assert projections.message.text() == "Finished: success."
    assert projections.results.tabs.count() >= 3  # tables, scalars, figures
    projections.results.folder_button.click()
    assert user.opened[-1] == root / "results" / "projection"
    assert not projections.results.report_button.isEnabled()

    # A second run asks before replacing the outputs; "no" keeps them.
    user.confirm_answer = False
    projections.run_button.click()
    assert user.confirmed
    assert projections.model.status == "done"
    user.confirm_answer = True
    projections.run_button.click()
    _wait(projections)
    assert projections.model.status == "done"

    # History shows the run and opens its folder.
    window.go_to(window.home)
    window.go_to(window.activity)  # the queue and the history
    assert window.history.table.rowCount() == 1
    window.history.table.setCurrentCell(0, 0)
    window.history.open_button.click()
    assert user.opened[-1] == root / "results" / "projection"
    opened = len(user.opened)
    window.history.table.setCurrentCell(-1, -1)
    window.history.open_button.click()
    assert len(user.opened) == opened

    # A config from the template is invalid until filled in; the error is shown.
    user.choice = "backtest"
    user.texts = ["mine"]
    backtests.new_button.click()
    assert backtests.model.selected == root / "configs" / "mine.toml"
    backtests.validate_button.click()
    assert backtests.message.text().startswith("Not valid: ValidationError")
    backtests.run_button.click()
    assert backtests.message.text().startswith("Not valid: ValidationError")
    user.texts = ["mine"]
    backtests.duplicate_button.click()
    assert backtests.message.text() == "mine.toml already exists."
    user.texts = [None]
    backtests.duplicate_button.click()
    user.choice = None
    backtests.new_button.click()
    portfolio.refresh()
    assert portfolio.configs.count() == 0
    window.close()


def test_home_errors_and_cancel(qapp: QApplication, tmp_path: Path) -> None:
    user = FakeUser(tmp_path / "missing")
    window = _window(user)
    window.home.open_button.click()
    assert "is not a folder" in window.home.message.text()
    user.folder = None
    window.home.create_button.click()
    assert window.workspace.root is None
    user.folder = tmp_path / "new"
    window.home.create_button.click()
    assert (tmp_path / "new" / "configs").is_dir()
    window.close()


def test_the_screen_shows_how_a_queued_run_ended(qapp: QApplication, tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    user = FakeUser(root)
    starter = HeldStarter()
    window = _window(user, starter=starter)
    window.home.open_button.click()
    screen = window.screen_for("projection")
    screen.configs.itemClicked.emit(screen.configs.item(0))
    screen.run_button.click()
    assert screen.model.status == RUNNING
    assert screen.message.text() == "Running… 0 s"
    starter.handles[-1].outcome = Outcome(error="RuntimeError: lost")
    window.tick()
    assert screen.model.status == "failed"
    assert screen.message.text() == "Failed: Refused before running: RuntimeError: lost"
    folder = root / "results" / "projection"
    folder.mkdir(parents=True)
    record = {"status": "failure", "error": "ValidationError: x", "outputs": {}, "scalars": {}}
    (folder / "record.json").write_text(json.dumps(record), encoding="utf-8")
    screen.run_button.click()  # replaces the earlier (failed) outputs: asked, and yes
    starter.handles[-1].outcome = Outcome(result=RunResult(folder, record))
    window.tick()
    assert screen.message.text() == "Failed: ValidationError: x"
    assert callable(app_main)
    window.close()


def test_frame_model_and_results_panel(qapp: QApplication, tmp_path: Path) -> None:
    model = FrameModel(pd.DataFrame({"x": [0.123456789, None]}, index=["a", "b"]), "en")
    assert (model.rowCount(), model.columnCount()) == (2, 2)
    assert model.data(model.index(0, 1)) == "0.123457"
    assert model.data(model.index(1, 1)) == "—"
    assert model.data(model.index(0, 0), Qt.ItemDataRole.ToolTipRole) is None
    assert model.data(QModelIndex()) is None
    assert model.headerData(0, Qt.Orientation.Horizontal) == "index"
    assert model.headerData(1, Qt.Orientation.Vertical) == "2"
    assert model.headerData(0, Qt.Orientation.Horizontal, Qt.ItemDataRole.ToolTipRole) is None
    assert model.rowCount(model.index(0, 0)) == 0
    assert model.columnCount(model.index(0, 0)) == 0
    opened: list[Path] = []
    panel = ResultsPanel("en", opened.append)
    report = tmp_path / "report.html"
    view = ResultView(
        output_dir=tmp_path,
        status="failure",
        error="x",
        tables=(TableView("t", "in_sample", pd.DataFrame({"a": [1]})),),
        scalars=(),
        figures=(),
        report=report,
    )
    panel.show_result(view)
    assert panel.tabs.tabText(0) == "t · in-sample"  # no kind: the table's own name
    assert panel.notice.text() == ""
    panel.show_result(replace(view, notice="Not a forecast."))
    assert panel.notice.text() == "Not a forecast."
    panel.report_button.click()
    assert opened == [report]
    panel.show_result(None)
    panel._open_report()
    panel._open_folder()
    assert opened == [report]


# ------------------------------------------------------------- 6.1c: language and settings
def _cell(table: QTableWidget, row: int, column: int) -> str:
    item = table.item(row, column)
    assert item is not None
    return item.text()


def _header(table: QTableWidget, column: int) -> str:
    return column_headers(table)[column]


def _selected(screen: ExperimentScreen) -> Path | None:
    """Read through a call, so the type checker does not narrow it."""
    return screen.model.selected


def _shell(user: FakeUser, store: MemoryStore) -> AppShell:
    return AppShell(
        kinds=KINDS,
        dialogs=user.dialogs(),
        settings=_settings(store, system="it_IT"),
        now=lambda: datetime(2026, 11, 12, tzinfo=UTC),
        starter=InlineStarter(KINDS),
        settings_file="C:/settings/qrlab-app.ini",
    )


def test_italian_window_and_language_switch(qapp: QApplication, tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    user, store = FakeUser(root), MemoryStore()
    shell = _shell(user, store)
    first = shell.window
    assert first.language == "it"  # from the system locale
    assert first.navigation.item(0).text() == "Home"
    assert first.footer["nav.settings"].accessibleName() == "Impostazioni"
    assert first.windowTitle() == "Quant Research Lab"
    first.home.open_button.click()
    assert first.windowTitle() == "Quant Research Lab — ws"
    assert "qrlab-app.ini" in first.settings_screen.file_label.text()
    assert first.settings_screen.about.text().startswith("Quant Research Lab ")
    first.footer["nav.settings"].click()

    # With a run in the queue the language cannot change: the user is told, the choice undone.
    first.queue.add(root / "configs" / "projection.toml")
    first._status(-1)  # waiting, not started: the status bar says so
    assert first.status_text.text() == "1 analisi in attesa."
    first.settings_screen.languages.setCurrentIndex(0)  # English
    assert user.informed == [
        "Non si può cambiare lingua mentre ci sono esecuzioni in attesa o in corso. Annullale "
        "prima nella schermata Attività."
    ]
    assert shell.window is first
    assert first.settings_screen.languages.currentData() == "it"
    assert store.entries.get("language") is None
    first.queue.cancel_all()

    # Otherwise the window is rebuilt in English, on the same screen and workspace.
    first.settings_screen.languages.setCurrentIndex(0)
    second = shell.window
    assert second is not first
    assert store.entries["language"] == "en"
    assert second.footer["nav.settings"].accessibleName() == "Settings"
    assert second.footer["nav.settings"].isChecked()
    assert second.page_keys[second.stack.currentIndex()] == "nav.settings"
    assert second.workspace.root == root
    assert "ws" in second.home.path_label.text()
    assert second.screen_for("projection").configs.count() == 1
    assert "window_geometry" in store.entries
    second.close()

    # Before any workspace, with the window on screen: the new window is shown too.
    other = _shell(FakeUser(None), MemoryStore())
    other.window.show()
    shown = other.window
    shown.settings_screen.languages.setCurrentIndex(0)
    assert other.window is not shown
    assert other.window.isVisible()
    assert other.window.workspace.root is None
    other.window.close()

    # A window on its own saves the choice; it applies at the next start.
    alone_store = MemoryStore()
    alone = _window(FakeUser(None), _settings(alone_store))
    alone.screen_for("projection").save_shortcut.activated.emit()  # nothing selected: no-op
    alone.settings_screen.languages.setCurrentIndex(1)
    assert alone_store.entries["language"] == "it"
    assert alone.language == "en"
    alone.close()


def _main_chart(panel: ResultsPanel) -> object:
    """Read the panel's main chart afresh (a helper, so type narrowing does not carry over)."""
    return panel.main_chart


def test_results_in_italian(qapp: QApplication, tmp_path: Path) -> None:
    frame = pd.DataFrame({"x": [0.0317, float("nan"), 1234567.891], "n": [1, 2, 2024]})
    model = FrameModel(frame, "it")
    assert [model.data(model.index(r, 0)) for r in range(3)] == ["0,0317", "—", "1.234.570"]
    assert model.data(model.index(2, 1)) == "2024"  # the plain row count is not a column
    panel = ResultsPanel("it", lambda path: None)
    view = ResultView(
        output_dir=tmp_path,
        status="success",
        error=None,
        tables=(TableView("weights", "in_sample", frame),),
        scalars=(("p", 0.25, "out_of_sample"), ("method", "hrp", "descriptive")),
        figures=(),
        report=None,
    )
    panel.show_result(view)
    assert panel.title.text().endswith(": riuscita")
    assert panel.tabs.tabText(0) == "weights · in campione"
    assert panel.tabs.tabText(1) == "Valori"
    scalars = panel.tabs.widget(1)
    assert isinstance(scalars, QTableWidget)
    assert _header(scalars, 2) == "Campione"
    assert [_cell(scalars, 0, c) for c in range(3)] == ["p", "0,25", "fuori campione"]
    assert [_cell(scalars, 1, c) for c in range(2)] == ["Metodo", "hrp"]  # a declared scalar

    # With its kind, a result shows labels and units (design note 14.6b, step R2).
    outcomes = pd.DataFrame(
        {"p_goal": [0.4995], "real_p50": [199888.5], "mystery": [1.23456789]},
        index=pd.Index(["balanced"], name="candidate"),
    )
    panel.show_result(
        replace(
            view,
            kind="future_lab",
            tables=(TableView("candidates", "in_sample", outcomes),),
            scalars=(("balanced_p_goal", 0.4995, "in_sample"),),
        )
    )
    assert panel.tabs.tabText(0) == "Esiti dei candidati · in campione"
    assert panel.notice.text().startswith("• Una distribuzione sotto le ipotesi dichiarate")
    assert panel.notice.text().endswith("non consulenza finanziaria.")
    assert panel.full_notice_button.isHidden()  # nothing recorded to show in full
    grid = panel.tabs.widget(0)
    assert isinstance(grid, QTableView)
    labelled = grid.model()
    headers = [labelled.headerData(c, Qt.Orientation.Horizontal) for c in range(4)]
    assert headers == ["Candidato", "Probabilità dell'obiettivo", "reale, 50° percentile",
                       "mystery"]  # fmt: skip
    cells = [labelled.data(labelled.index(0, c)) for c in range(4)]
    assert cells == ["balanced", "50,0 %", "199.889", "1,23457"]  # undeclared: as recorded
    tip = Qt.ItemDataRole.ToolTipRole
    assert labelled.headerData(1, Qt.Orientation.Horizontal, tip) is None  # no help for this one
    assert labelled.headerData(0, Qt.Orientation.Vertical, tip) is None
    scalars = panel.tabs.widget(1)
    assert isinstance(scalars, QTableWidget)
    assert [_cell(scalars, 0, c) for c in range(2)] == [
        "balanced: probabilità dell'obiettivo", "50,0 %"
    ]  # fmt: skip
    # The answer first (design note 14.6b, R3): cards, the main chart, the details folded.
    fan = pd.DataFrame(
        {"balanced_p50": [50000.0, 51000.0, 52500.0], "balanced_p5": [50000.0, 49000.0, 48000.0]},
        index=pd.Index(["2026-12-31", "2027-01-31", "2027-02-28"], name="date"),
    )
    cards = (
        Headline("balanced: chance of the goal", "balanced: probabilità dell'obiettivo", 0.4995,
                 Unit.PERCENT, "in_sample"),
        Headline("growth: chance of the goal", "growth: probabilità dell'obiettivo", 0.5435,
                 Unit.PERCENT, "in_sample"),
    )  # fmt: skip
    said = Answer("growth reaches the goal in 54.4% of the simulated futures.",
                  "growth raggiunge l'obiettivo nel 54,4 % dei futuri simulati.", ())  # fmt: skip
    panel.show_result(
        replace(view, kind="future_lab", headlines=cards,
                tables=(TableView("fan_real", "in_sample", fan),), scalars=(),
                chart=chart_plan("future_lab", fan, {}), answer=said)
    )  # fmt: skip
    # The sentence first (design note 14.6b, R9), in the panel's language.
    assert panel.answer.text() == "growth raggiunge l'obiettivo nel 54,4 % dei futuri simulati."
    assert not panel.answer.isHidden()
    assert panel.answer.accessibleName() == "Il risultato in una frase"
    assert panel.cards.count() == 2
    first = panel.cards.itemAt(0)
    card = None if first is None else first.widget()
    assert card is not None
    texts = [label.text() for label in card.findChildren(QLabel)]
    assert texts == ["balanced: probabilità dell'obiettivo", "50,0 %", "in campione"]
    assert panel.main_chart is not None
    assert panel.main_chart.chart.columns == ("balanced, 50° percentile",)  # p50 only, labelled
    assert panel.details.isHidden()
    assert not panel.details_button.isHidden()
    panel.details_button.click()
    assert not panel.details.isHidden()
    # A result without an answer to show opens on its details; nothing stays from before.
    panel.show_result(replace(view, kind="study_one_over_n", headlines=(), scalars=()))
    assert panel.cards.count() == 0
    assert panel.answer.isHidden()
    assert _main_chart(panel) is None
    assert not panel.details.isHidden()
    assert panel.details_button.isHidden()
    # A kind with a main chart whose table is missing draws none.
    panel.show_result(replace(view, kind="future_lab", headlines=cards, scalars=()))
    assert _main_chart(panel) is None
    assert panel.cards.count() == 2
    # A sentence alone is an answer too: the details stay folded.
    panel.show_result(replace(view, kind="future_lab", headlines=(), scalars=(), answer=said))
    assert panel.details.isHidden()

    # Regression: a plain row count is not shown, so it is never read as a block's weight.
    frontier = pd.DataFrame({"point": [1, 2], "euro_cash": [0.3, 0.1]})
    rows = FrameModel(frontier, "it", "construction_lab", "frontier")
    assert rows.columnCount() == 2
    assert [rows.headerData(c, Qt.Orientation.Horizontal) for c in range(2)] == [
        "Punto", "Liquidità in euro"
    ]  # fmt: skip
    assert rows.data(rows.index(1, 1)) == "10,0 %"
    help_frame = pd.DataFrame({"effective_bets": [2.5]})
    panel.show_result(
        replace(view, kind="construction_lab", tables=(TableView("portfolios", "in_sample",
                                                                 help_frame),))
    )  # fmt: skip
    grid = panel.tabs.widget(0)
    assert isinstance(grid, QTableView)
    assert grid.model().headerData(0, Qt.Orientation.Horizontal, tip).startswith("Quante")
    panel.show_result(replace(view, kind="shock_lab", notice="Shocks are stated what-ifs."))
    assert panel.notice.text().startswith("• Ipotesi dichiarate")
    assert not panel.full_notice_button.isHidden()
    assert panel.full_notice.isHidden()
    panel.full_notice_button.click()
    assert not panel.full_notice.isHidden()
    assert panel.full_notice.text() == "Shocks are stated what-ifs."
    panel.show_result(replace(view, kind="shock_lab", notice="Again."))
    assert panel.full_notice.isHidden()  # a new result starts folded


def test_data_and_history_in_italian(qapp: QApplication, tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    user = FakeUser(root)
    window = _window(user, _settings(MemoryStore({"language": "it"})))
    window.home.open_button.click()
    window.data.refresh()
    assert _cell(window.data.table, 0, 2) == "10/11/2026"
    assert _cell(window.data.table, 0, 4) == "sì"
    assert _header(window.data.table, 0) == "Fonte"
    screen = window.screen_for("projection")
    screen.configs.itemClicked.emit(screen.configs.item(0))
    screen.run_button.click()
    _wait(screen)
    assert screen.message.text() == "Esecuzione terminata: riuscita."
    # Regression (22.12, B6): the list's second line was cut ("23:29:30 UTC · ri…").
    screen.refresh()
    item = screen.configs.item(0)
    last = item.text().split("\n")[1]
    assert last.endswith("riuscita")
    assert last.count(":") == 1  # HH:MM: the seconds are in the tooltip and the run's list
    assert screen.configs.wordWrap()
    assert "UTC" in item.toolTip()
    assert item.toolTip().count(":") >= 2
    window.history.refresh()
    assert _cell(window.history.table, 0, 3) == "riuscita"
    finished = _cell(window.history.table, 0, 0)
    assert finished.endswith(" UTC")
    assert finished[2] == "/"  # dd/mm/yyyy
    window.close()


def test_unsaved_edits_are_never_lost_silently(qapp: QApplication, tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    first_path = root / "configs" / "projection.toml"
    second_path = root / "configs" / "second.toml"
    original = first_path.read_text(encoding="utf-8")
    second_path.write_text(original, encoding="utf-8")
    user = FakeUser(root)
    window = _window(user)
    window.home.open_button.click()
    screen = window.screen_for("projection")
    assert screen.editor.isReadOnly()  # nothing selected yet
    screen.configs.itemClicked.emit(screen.configs.item(0))
    assert screen.model.selected == first_path
    screen.configs.itemClicked.emit(screen.configs.item(0))  # the same config: no question
    assert user.asked_save == []
    screen.editor.setPlainText(original + "\n# edited")
    assert screen.model.dirty

    # Cancel keeps the edit and the selection.
    user.save_answer = None
    screen.configs.itemClicked.emit(screen.configs.item(1))
    assert user.asked_save == ["projection.toml has unsaved changes. Save them?"]
    assert screen.model.selected == first_path
    assert screen.editor.toPlainText().endswith("# edited")
    # Listed by its name and its last run (design note 14.6b, R10); the file is in the tooltip.
    assert screen.configs.currentItem().text() == "example-savings-projection\nnever run"
    # Since 22.12 (B6) the tooltip has the name, the full last run and the file.
    assert screen.configs.currentItem().toolTip().endswith("\nprojection.toml")
    screen.new_button.click()  # cancelled at the question about unsaved edits
    screen.duplicate_button.click()
    assert len(user.asked_save) == 3

    # Discard drops the edit; the file is unchanged.
    user.save_answer = "discard"
    screen.configs.itemClicked.emit(screen.configs.item(1))
    assert screen.model.selected == second_path
    assert first_path.read_text(encoding="utf-8") == original

    # Save writes the edit before moving on.
    screen.editor.setPlainText(original + "\n# second")
    user.save_answer = "save"
    screen.configs.itemClicked.emit(screen.configs.item(0))
    assert second_path.read_text(encoding="utf-8").endswith("# second")
    assert screen.model.selected == first_path

    # Ctrl+S saves; F5 reloads the screen on show.
    screen.editor.setPlainText(original + "\n# shortcut")
    screen.save_shortcut.activated.emit()
    assert first_path.read_text(encoding="utf-8").endswith("# shortcut")
    for key in ALL_PAGES:
        window.go_to_key(key)
        window.refresh_shortcut.activated.emit()

    # Opening another workspace asks first, then resets every screen.
    screen.editor.setPlainText(original + "\n# pending")
    user.save_answer = None
    other = tmp_path / "other"
    user.folder = other
    window.home.create_button.click()
    assert window.workspace.root == root  # cancelled
    user.save_answer = "discard"
    window.home.create_button.click()
    assert window.workspace.root == other
    assert _selected(screen) is None
    assert screen.editor.toPlainText() == ""
    window.close()


def test_closing_with_runs_queued_asks_first(qapp: QApplication, tmp_path: Path) -> None:
    store = MemoryStore()
    root = _workspace(tmp_path)
    user = FakeUser(root)
    starter = HeldStarter()
    window = _window(user, _settings(store), starter)
    window.home.open_button.click()
    window.show()
    screen = window.screen_for("projection")
    screen.configs.itemClicked.emit(screen.configs.item(0))
    screen.run_button.click()  # running, and held
    question = "Runs waiting or running: 1. Cancel them and go on?"
    user.confirm_answer = False
    assert not window.close()
    other = tmp_path / "other"
    user.folder = other
    window.home.create_button.click()  # changing workspace asks too
    assert user.confirmed == [question, question]
    assert window.workspace.root == root
    user.save_answer = None  # yes to cancelling, then Cancel at an unsaved edit: nothing happens
    user.confirm_answer = True
    screen.model.set_text(screen.model.text + "\n")
    assert not window.close()
    assert screen.model.status == RUNNING
    screen.model.revert()
    window.resize(700, 500)
    assert window.close()
    assert screen.model.status == "cancelled"
    assert screen.message.text() == "Cancelled; there were no earlier results."
    assert store.entries["window_geometry"]
    reopened = _window(user, _settings(store))  # the size comes back
    assert reopened.height() == 500  # not the default 800 (offscreen, the width has a minimum)
    reopened.close()


def test_recent_workspaces_on_home_and_settings(qapp: QApplication, tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    gone = tmp_path / "gone"
    gone.mkdir()
    settings = _settings(MemoryStore())
    settings.remember(gone)
    gone.rmdir()
    user = FakeUser(root)
    window = _window(user, settings)
    assert window.home.recent.count() == 1
    missing = window.home.recent.item(0)
    assert missing.text().endswith("(not found)")
    window.home.recent.itemClicked.emit(missing)  # disabled: nothing happens
    assert window.workspace.root is None
    window.home.open_button.click()
    assert [r.path for r in settings.recent()] == [root.resolve(), gone.resolve()]

    reopened = _window(user, settings)
    assert reopened.home.recent.item(0).text() == str(root.resolve())
    reopened.home.recent.itemClicked.emit(reopened.home.recent.item(0))
    assert reopened.workspace.root == root.resolve()

    page = reopened.settings_screen
    assert page.recent.count() == 2
    page.recent.setCurrentRow(-1)
    page.remove_button.click()  # nothing selected: nothing removed
    assert page.recent.count() == 2
    page.recent.setCurrentRow(1)
    page.remove_button.click()
    assert [r.path for r in settings.recent()] == [root.resolve()]
    assert reopened.home.recent.count() == 1
    page.clear_button.click()
    assert settings.recent() == []
    assert reopened.home.recent.count() == 0
    window.close()
    reopened.close()


def test_settings_file_round_trip(qapp: QApplication, tmp_path: Path) -> None:
    path = tmp_path / "qrlab-app.ini"
    store = QtSettingsStore.at(path)
    assert Path(store.file_name) == path
    assert store.get("language") is None
    settings = SettingsViewModel(store, system_language="en")
    odd = tmp_path / "Città, 2026" / "a b"
    odd.mkdir(parents=True)
    settings.remember(odd)
    settings.set_language("it")
    again = SettingsViewModel(QtSettingsStore.at(path), system_language="en")
    assert again.language == "it"
    assert [r.path for r in again.recent()] == [odd.resolve()]
    with pytest.raises(ValueError, match="INI"):
        QtSettingsStore(QSettings(str(tmp_path / "x.conf"), QSettings.Format.NativeFormat))


def test_the_full_portfolio_example_runs_in_the_app(qapp: QApplication, tmp_path: Path) -> None:
    """Two currencies, input groups, look-through and tracking, run from the app (7.4b)."""
    root = tmp_path / "ws"
    (root / "configs").mkdir(parents=True)
    full = ROOT / "configs" / "experiments" / "example_portfolio_report_full.toml"
    text = full.read_text(encoding="utf-8")
    text = text.replace('"../../', f'"{ROOT.as_posix()}/').replace(
        '"../', f'"{(ROOT / "configs").as_posix()}/'
    )
    start = text.index('directory = "')
    end = text.index('"', start + len('directory = "'))
    text = text[:start] + 'directory = "../results/full"' + text[end + 1 :]
    (root / "configs" / "full.toml").write_text(text, encoding="utf-8")
    user = FakeUser(root)
    window = _window(user)
    window.home.open_button.click()
    portfolio = window.screen_for("portfolio_report")
    portfolio.refresh()
    assert portfolio.configs.count() == 1
    portfolio.configs.itemClicked.emit(portfolio.configs.item(0))
    portfolio.validate_button.click()
    assert portfolio.message.text().startswith("Valid: example-portfolio-report-full")
    portfolio.run_button.click()
    _wait(portfolio)
    assert portfolio.message.text() == "Finished: success."
    tabs = [portfolio.results.tabs.tabText(i) for i in range(portfolio.results.tabs.count())]
    assert "Exposures · descriptive" in tabs
    assert portfolio.results.report_button.isEnabled()
    window.close()


# --------------------------------------------------------------------------- Portfolio screen
class Forms:
    """Fills each form the Portfolio screen opens, as a user would, then answers OK or Cancel.

    Each entry is ``(values, ok)``: the text to type into each field (a choice by its value,
    a date as ``YYYY-MM-DD``), and whether OK is pressed (design note 14.6b, R6).
    """

    def __init__(self) -> None:
        self.answers: list[tuple[dict[str, str], bool]] = []
        self.opened: list[QDialog] = []

    def __call__(self, dialog: QDialog) -> bool:
        self.opened.append(dialog)
        values, ok = self.answers.pop(0)
        widgets: dict[str, QWidget] = {}
        if isinstance(dialog, TransactionDialog):
            widgets = {**dialog.fields, **dialog.currencies}
        elif isinstance(dialog, InstrumentDialog):
            widgets = dict(dialog.widgets)
        for name, text in values.items():
            widget = widgets[name]
            if isinstance(widget, QDateEdit):
                widget.setDate(QDate.fromString(text, "yyyy-MM-dd"))
            elif isinstance(widget, QComboBox) and not widget.isEditable():
                widget.setCurrentIndex(widget.findData(text))
            elif isinstance(widget, QComboBox):
                widget.setCurrentText(text)
            else:
                assert isinstance(widget, QLineEdit)
                widget.setText(text)
        return ok


def _cells(table: QTableWidget, row: int) -> list[str]:
    return [table.item(row, c).text() for c in range(table.columnCount())]  # type: ignore[union-attr]


def test_a_portfolio_built_on_the_screen(qapp: QApplication, tmp_path: Path) -> None:
    """The 8.8a starting position described in forms, saved, then a report config made."""
    root = _workspace(tmp_path)
    user = FakeUser(root)
    window = _window(user)
    window.home.open_button.click()
    screen = window.portfolios
    forms = Forms()
    screen.open_dialog = forms
    window.go_to(screen)
    assert window.stack.currentWidget() is screen
    assert not screen.save_button.isEnabled()
    user.texts = ["mine"]
    screen.new_button.click()
    assert [screen.portfolios.item(i).text() for i in range(screen.portfolios.count())] == ["mine"]
    assert screen.save_button.isEnabled()

    # A fund, in its form: chosen values by name, the rest typed.
    forms.answers = [({
        "isin": "IE0000000012", "name": "Example World Equity UCITS ETF",
        "instrument_type": "etf", "asset_class": "equity", "currency": "EUR",
        "as_of": "2026-01-02", "source": "synthetic example", "ter": "0,20",
    }, True)]  # fmt: skip
    screen.add_instrument_button.click()
    assert screen.model.instruments[0]["ter"] == "0.002"  # typed in percent, written exactly
    assert _cells(screen.instruments, 0) == [
        "Example World Equity UCITS ETF", "IE0000000012", "ETF", "Equity", "EUR", "0.2",
    ]  # fmt: skip
    assert screen.message.text() == ""  # the fund is valid as it is
    user.texts = ["2026-01-02"]
    screen.start_button.click()
    assert screen.message.text().startswith("Added a transfer in per instrument")
    assert screen.transactions.rowCount() == 2
    header = column_headers(screen.transactions)
    assert header == ["Date", "Kind", "Fund", "Units", "Price", "Amount", "Fees", "Taxes", "Note"]

    # Each row is filled in its own form: a deposit has an amount, a transfer in has none.
    forms.answers = [({"amount": "1000"}, True)]
    screen.transactions.doubleClicked.emit(screen.transactions.model().index(0, 0))
    deposit = forms.opened[-1]
    assert isinstance(deposit, TransactionDialog)
    assert deposit.windowTitle() == "Deposit"
    assert "isin" not in deposit.fields
    forms.answers = [({"quantity": "100", "price": "50"}, True)]
    screen.transactions.doubleClicked.emit(screen.transactions.model().index(1, 0))
    transfer = forms.opened[-1]
    assert isinstance(transfer, TransactionDialog)
    assert "amount" not in transfer.fields  # a transfer in has no amount
    assert transfer.fields["isin"].currentData() == "IE0000000012"  # type: ignore[attr-defined]
    assert _cells(screen.transactions, 1)[:5] == [
        "2026-01-02", "Transfer in", "Example World Equity UCITS ETF", "100", "50 EUR",
    ]  # fmt: skip

    screen.save_button.click()  # the cost is optional, but the deposit date is set: valid
    assert screen.message.text() == "Valid and saved: 2 transactions, 1 instruments."
    forms.answers = [({"quantity": "-5"}, True)]
    screen.transactions.doubleClicked.emit(screen.transactions.model().index(1, 0))
    assert screen.message.text().startswith("Transactions, row 2: line 3: negative quantity")
    assert screen.transactions.currentRow() == 1  # said at once, before saving
    screen.save_button.click()
    assert screen.message.text().startswith("Transactions, row 2: line 3: negative quantity")
    forms.answers = [({"quantity": "100", "cost": "40"}, True)]
    screen.transactions.doubleClicked.emit(screen.transactions.model().index(1, 0))
    assert screen.model.transactions[1]["cost_currency"] == "EUR"  # the price's currency
    screen.save_button.click()
    assert screen.message.text().startswith("Valid and saved")

    # A new transaction: its kind by name, then its form; Cancel adds nothing.
    user.choice = "Sell"
    forms.answers = [({"quantity": "10"}, False)]
    screen.add_button.click()
    assert screen.transactions.rowCount() == 2
    user.choice = "Buy"
    forms.answers = [({"trade_date": "2026-02-02", "quantity": "10", "price": "51,5",
                       "price_currency": "EUR"}, True)]  # fmt: skip
    screen.add_button.click()
    assert screen.transactions.rowCount() == 3
    added = screen.model.transactions[2]
    assert (added["kind"], added["trade_date"], added["price"]) == ("buy", "2026-02-02", "51.5")
    assert added["isin"] == "IE0000000012"  # the only fund, offered first
    screen.transactions.setCurrentCell(2, 0)
    screen.remove_button.click()
    assert screen.transactions.rowCount() == 2
    user.choice = "Nonsense"  # not a kind's name: nothing is opened
    screen.add_button.click()
    assert screen.transactions.rowCount() == 2
    screen.tabs.setCurrentWidget(screen.instruments)
    screen.instruments.setCurrentCell(-1, -1)
    screen.remove_button.click()  # nothing selected: nothing removed
    assert screen.instruments.rowCount() == 1

    # A fund reopened and closed with OK changes nothing (its TER keeps its text).
    forms.answers = [({}, True)]
    screen.instruments.doubleClicked.emit(screen.instruments.model().index(0, 0))
    assert not screen.model.dirty
    forms.answers = [({"ter": ""}, True)]  # blank: not known
    screen.instruments.doubleClicked.emit(screen.instruments.model().index(0, 0))
    assert screen.model.instruments[0]["ter"] == "unknown"

    user.texts = ["mine-report"]
    screen.save_button.click()
    screen.report_button.click()
    report = window.screen_for("portfolio_report")
    assert window.stack.currentWidget() is report
    assert report.model.selected == root / "configs" / "mine-report.toml"
    assert 'transactions_format = "native"' in report.editor.toPlainText()
    user.texts = ["mine-report"]
    screen.report_button.click()
    assert screen.message.text() == "mine-report.toml already exists."

    # A report config with unsaved edits is not replaced by a new one without asking.
    report.editor.setPlainText(report.editor.toPlainText() + "\n# my note\n")
    user.save_answer = None
    user.texts = ["other-report"]
    screen.report_button.click()
    assert report.model.selected == root / "configs" / "mine-report.toml"
    assert (root / "configs" / "other-report.toml").is_file()

    # Removing an instrument row.
    screen.tabs.setCurrentWidget(screen.instruments)
    screen.instruments.setCurrentCell(0, 0)
    screen.remove_button.click()
    assert screen.instruments.rowCount() == 0
    window.close()


def test_portfolio_screen_guards(qapp: QApplication, tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    user = FakeUser(root)
    window = _window(user)
    screen = window.portfolios
    screen.open_dialog = lambda dialog: True  # every form accepted as it opens
    screen.refresh()
    assert screen.message.text() == "Open a workspace first (Home)."
    window.home.open_button.click()
    assert screen._save() is False  # no portfolio: a defensive path the buttons never reach
    assert screen.message.text() == "No portfolio is selected."
    user.texts = ["a/b"]
    screen.new_button.click()
    assert screen.message.text() == "'a/b' is not a valid file name."
    user.texts = ["first", "second"]
    screen.new_button.click()
    screen.new_button.click()
    user.texts = [None]
    screen.start_button.click()  # cancelled
    user.texts = ["2026-01-02"]
    screen.start_button.click()
    assert screen.message.text() == "Add the instruments first."
    user.choice = None
    screen.add_button.click()  # cancelled
    user.texts = [None]
    screen.report_button.click()  # cancelled
    user.texts = ["r"]
    screen.report_button.click()
    assert screen.message.text() == "Validate and save the portfolio first."
    screen.save_button.click()
    assert screen.message.text() == "Transactions: there are no transactions"

    # Unsaved edits: cancel keeps them, discard drops them, save that fails stays.
    screen.add_instrument_button.click()
    user.save_answer = None
    screen.portfolios.itemClicked.emit(screen.portfolios.item(0))
    assert screen.model.selected == "second"
    user.save_answer = "save"
    screen.portfolios.itemClicked.emit(screen.portfolios.item(0))
    assert screen.model.selected == "second"
    assert screen.message.text().startswith("Instruments, row 1:")
    user.save_answer = "discard"
    screen.portfolios.itemClicked.emit(screen.portfolios.item(0))
    assert screen.model.selected == "first"
    screen.portfolios.itemClicked.emit(screen.portfolios.item(0))  # same one: nothing to do
    (root / "portfolios" / "second" / "transactions.csv").write_text("x\n", encoding="utf-8")
    screen.portfolios.itemClicked.emit(screen.portfolios.item(1))
    assert screen.message.text().startswith("Cannot read second:")
    user.texts = [None]
    screen.new_button.click()  # cancelled
    screen.add_instrument_button.click()
    user.save_answer = None
    user.texts = ["third"]
    screen.new_button.click()  # unsaved edits, cancelled: no new portfolio
    assert "third" not in screen.model.names
    window.close()


def test_the_data_screen_imports_a_downloaded_file(qapp: QApplication, tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    user = FakeUser(root)
    window = _window(user)
    window.home.open_button.click()
    download = tmp_path / "holdings.csv"
    download.write_bytes(b"Ticker,Name\nAAPL,APPLE\n")
    screen = window.data
    screen.import_button.click()  # no file picked: nothing happens
    user.file = download
    user.texts = [None]
    screen.import_button.click()  # no dataset name: nothing happens
    assert screen.table.rowCount() == 1
    user.texts = ["holdings-world"]
    screen.import_button.click()
    assert screen.table.rowCount() == 2
    assert screen.message.text() == (
        "holdings.csv imported as holdings-world, unchanged, with its provenance."
    )
    user.texts = ["../up"]
    screen.import_button.click()
    assert screen.message.text() == "'../up' is not a valid file name."
    window.close()


def _form_model(screen: ExperimentScreen) -> FormModel | None:
    """Return the model the form shows, read afresh."""
    return screen.form.model


def _loses_comments(screen: ExperimentScreen) -> bool:
    """Return whether saving would drop comments, read afresh."""
    return screen.model.loses_comments


def test_the_form_and_toml_tabs_edit_the_same_config(qapp: QApplication, tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    path = root / "configs" / "projection.toml"
    original = path.read_text(encoding="utf-8")
    assert has_comments(original)
    broken = root / "configs" / "unknown_key.toml"
    broken.write_text(original.replace("[parameters]", "[parameters]\nnope = 1"), "utf-8")
    user = FakeUser(root)
    window = _window(user)
    window.home.open_button.click()
    screen = window.screen_for("projection")
    form_tab, toml_tab = ExperimentScreen.FORM_TAB, ExperimentScreen.TOML_TAB
    assert screen.tabs.currentIndex() == form_tab
    assert _form_model(screen) is None
    assert not screen.form.isEnabled()  # nothing selected

    # The page shows the selected config; an edit there writes the TOML text.
    screen.open_config(path)
    assert screen.tabs.currentIndex() == form_tab
    assert screen.form.isEnabled()
    edit = screen.form.editors[("parameters", "paths")]
    assert isinstance(edit, TextBox)
    edit.edit.setText("60")
    edit.edit.textEdited.emit("60")
    assert tomllib.loads(screen.editor.toPlainText())["parameters"]["paths"] == 60
    assert screen.model.dirty
    assert _loses_comments(screen) is True

    # Saving, validating and running ask first, because the comments would be lost.
    question = "Saving from the form writes projection.toml without its comments. Save anyway?"
    user.confirm_answer = False
    screen.save_button.click()
    screen.validate_button.click()
    screen.run_button.click()
    user.save_answer = "save"
    assert not screen.confirm_discard()  # Save, then No to the comments: nothing happens
    assert user.confirmed == [question] * 4
    assert path.read_text(encoding="utf-8") == original
    user.confirm_answer = True
    screen.save_button.click()
    saved = path.read_text(encoding="utf-8")
    assert saved == screen.editor.toPlainText()
    assert not has_comments(saved)
    assert tomllib.loads(saved) == {**tomllib.loads(original), "parameters": {
        **tomllib.loads(original)["parameters"], "paths": 60}}  # fmt: skip

    # The TOML tab and back: the form reads the text as edited.
    screen.tabs.setCurrentIndex(toml_tab)
    screen.editor.setPlainText(saved.replace("paths = 60", "paths = 70"))
    screen.tabs.setCurrentIndex(form_tab)
    shown = _form_model(screen)
    assert shown is not None
    assert shown.value(("parameters", "paths")) == 70
    assert _loses_comments(screen) is False  # the saved file has no comments any more

    # Text the form cannot show stays in the TOML tab, with the reason.
    screen.tabs.setCurrentIndex(toml_tab)
    screen.editor.setPlainText("[parameters\n")
    screen.tabs.setCurrentIndex(form_tab)
    assert screen.tabs.currentIndex() == toml_tab
    assert screen.message.text().startswith("The form needs valid TOML")
    user.save_answer = "discard"
    screen.open_config(broken)  # opened in the TOML tab, where it stays
    assert screen.model.selected == broken
    screen.tabs.setCurrentIndex(form_tab)
    assert screen.tabs.currentIndex() == toml_tab
    assert screen.message.text() == (
        "The form cannot show this config, so it stays in the TOML tab: "
        "[parameters]: unknown keys ['nope']"
    )
    assert _form_model(screen) is None
    screen.reset()
    screen.tabs.setCurrentIndex(form_tab)
    assert _form_model(screen) is None
    window.close()


def test_the_queue_screen_and_cancel(qapp: QApplication, tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    second = root / "configs" / "second.toml"
    text = (root / "configs" / "projection.toml").read_text(encoding="utf-8")
    second.write_text(text.replace("results/projection", "results/second"), encoding="utf-8")
    user = FakeUser(root)
    starter = HeldStarter()
    window = _window(user, starter=starter)
    window.home.open_button.click()
    screen = window.screen_for("projection")
    screen.refresh()
    screen.configs.itemClicked.emit(screen.configs.item(0))  # projection.toml
    screen.run_button.click()
    screen.configs.itemClicked.emit(screen.configs.item(1))  # second.toml
    screen.run_button.click()
    assert screen.message.text() == "Waiting: number 2 in line."
    assert screen.editor.isReadOnly()  # a queued config is not edited
    assert not screen.form.isEnabled()

    # The Queue screen lists both; Cancel ends the selected one, the next one starts.
    window.go_to(window.activity)
    table = window.queue_screen.table
    assert table.rowCount() == 2
    assert [_cell(table, r, 3) for r in range(2)] == ["running", "waiting"]
    window.queue_screen.cancel_button.click()  # nothing selected
    table.setCurrentCell(0, 0)
    window.queue_screen.cancel_button.click()
    assert [_cell(table, r, 3) for r in range(2)] == ["cancelled", "running"]
    assert _cell(table, 0, 5) == "Cancelled; there were no earlier results."
    assert table.currentRow() == 0  # the selection stays
    window.queue_screen.open_button.click()  # no output folder: nothing opens
    assert user.opened == []
    assert screen.message.text() == "Running… 0 s"  # second.toml, still selected

    # Cancel on the analysis screen; then the earlier outputs folder can be opened.
    screen.cancel_button.click()
    assert screen.model.status == "cancelled"
    assert screen.message.text() == "Cancelled; there were no earlier results."
    (root / "results" / "second").mkdir(parents=True)
    table.setCurrentCell(1, 0)
    window.queue_screen.open_button.click()
    assert user.opened == [root / "results" / "second"]
    screen.cancel_button.clicked.emit()  # nothing active (the button is off): nothing
    window.queue_screen.clear_button.click()
    assert table.rowCount() == 0

    # A run that ends refreshes History; the live seconds go on the Queue screen.
    screen.run_button.click()
    clock = window.queue.entries[-1]
    assert clock.started is not None
    clock.started -= 5
    window.tick()
    assert _cell(table, 0, 4) == "5"
    starter.handles[-1].outcome = Outcome(exit_code=1)
    window.tick()
    assert screen.message.text().startswith("Failed: The run's process ended unexpectedly")
    window.close()


def test_the_window_has_the_icon(qapp: QApplication) -> None:
    assert ICON.is_file()
    window = _window(FakeUser(None))
    assert not window.windowIcon().isNull()
    window.close()


def test_exporting_a_report_as_pdf(qapp: QApplication, tmp_path: Path) -> None:
    folder = tmp_path / "results" / "my-report"
    folder.mkdir(parents=True)
    report = folder / "report.html"
    report.write_text("<html><body><h1>Report</h1><p>Body</p></body></html>", encoding="utf-8")
    view = ResultView(
        output_dir=folder,
        status="success",
        error=None,
        tables=(),
        scalars=(),
        figures=(),
        report=report,
    )
    chosen: list[Path | None] = [tmp_path / "exports" / "my-report.pdf"]
    asked: list[tuple[str, str]] = []

    def pick(title: str, name: str) -> Path | None:
        asked.append((title, name))
        return chosen[0]

    panel = ResultsPanel("en", lambda path: None, pick, today=lambda: date(2026, 11, 17))
    assert panel.output_name() == ""
    panel.pdf_button.clicked.emit()  # nothing shown: nothing happens
    assert asked == []
    panel.show_result(view)
    assert panel.output_name() == "my-report"
    assert panel.pdf_button.isEnabled()
    panel.pdf_button.click()
    assert asked == [("Export PDF…", "my-report.pdf")]
    assert (tmp_path / "exports" / "my-report.pdf").read_bytes().startswith(b"%PDF")
    assert panel.export_message.text().startswith("PDF saved: ")
    assert not (folder / "report.pdf").exists()  # never into the output folder
    chosen[0] = None  # cancelled
    panel.show_result(view)
    panel.pdf_button.click()
    assert panel.export_message.text() == ""
    chosen[0] = tmp_path  # a folder: the PDF cannot be written there
    panel.pdf_button.click()
    assert panel.export_message.text().startswith("The PDF could not be written:")
    report.unlink()
    panel.pdf_button.click()
    assert panel.export_message.text() == f"The report file is no longer there: {report}"
    alone = ResultsPanel("it", lambda path: None)
    alone.show_result(view)
    assert not alone.pdf_button.isEnabled()  # no save dialog given
    assert alone.pdf_button.text() == "Esporta PDF…"


def test_a_later_start_brings_the_window_forward(qapp: QApplication, tmp_path: Path) -> None:
    """Regression (22.12, B8): a second start opened a second window; now the first answers."""
    root = _workspace(tmp_path)
    user, store = FakeUser(root), MemoryStore()
    shell = _shell(user, store)
    window = shell.window
    window.showMinimized()
    shell.later_start("")
    assert window.isVisible()
    assert not window.isMinimized()
    assert shell.window is window  # no second window
    # With a project that is no project file, Home says why; nothing else opens.
    shell.later_start(str(tmp_path / "missing.qrlab"))
    assert shell.window is window
    assert window.navigation.currentRow() == 0
    assert "missing.qrlab" in window.home.message.text()
    window.close()


def test_a_broken_data_link_is_said_on_home_and_data(qapp: QApplication, tmp_path: Path) -> None:
    """Regression (22.12, B9): after a folder move the data link pointed nowhere, silently."""
    import shutil
    import sys

    root = _workspace(tmp_path)
    target = tmp_path / "moved" / "raw"
    target.parent.mkdir()
    shutil.move(str(root / "data" / "raw"), str(target))
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(root / "data" / "raw"))
    else:
        (root / "data" / "raw").symlink_to(target, target_is_directory=True)
    target.parent.rename(tmp_path / "moved again")  # the stored files are read-only: kept
    window = _window(FakeUser(root), _settings(MemoryStore({"language": "it"})))
    window.home.open_button.click()
    assert "collegamento ai dati è rotto" in window.home.data_label.text()
    assert str(target) in window.home.data_label.text()
    window.data.refresh()
    assert "collegamento ai dati è rotto" in window.data.message.text()
    assert window.data.empty.isHidden()
    window.close()
