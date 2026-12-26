"""Off-screen tests of the guided form (14.6b, step R4)."""

from __future__ import annotations

import hashlib
import tomllib
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from qrlab.data.provenance import Provenance
from qrlab.data.store import RawStore
from qrlab.experiments.guided import questions
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _blocks as b
from qrlab_app.block_picker import BlockPicker
from qrlab_app.form import FieldPath, FormModel
from qrlab_app.guided_widgets import GuidedView
from qrlab_app.runs import RunHandle, RunQueue
from qrlab_app.screens import ExperimentScreen
from qrlab_app.viewmodels import ExperimentViewModel, WorkspaceViewModel
from qrlab_app.widgets import Dialogs
from table_helpers import column_headers

ROOT = Path(__file__).parents[3]
CONFIGS = ROOT / "configs" / "experiments"
BLOCK_FILES = ROOT / "examples" / "data" / "blocks"
EXAMPLES = sorted([*CONFIGS.glob("*.toml"), *(ROOT / "configs/studies").glob("*.toml")])
FILES = {
    "F-F_Research_Data_Factors": "F-F_Research_Data_Factors_CSV.zip",
    "Developed_3_Factors": "Developed_3_Factors_CSV.zip",
    "eurofxref-hist": "eurofxref-hist.zip",
    "eonia": "eonia.csv",
    "estr": "estr.csv",
    "hicp_euro_area": "hicp_euro_area.csv",
    "yc_aaa_spot_9y": "yc_aaa_spot_9y.csv",
    "yc_aaa_spot_10y": "yc_aaa_spot_10y.csv",
}


def _store(root: Path, *, skip: str = "") -> RawStore:
    store = RawStore(root)
    for dataset, name in FILES.items():
        if dataset == skip:
            continue
        content = (BLOCK_FILES / name).read_bytes()
        store.put(
            content,
            Provenance(
                source=b.source_of(dataset),
                dataset=dataset,
                url=f"file:{dataset}",
                retrieved_at=datetime(2026, 11, 18, tzinfo=UTC),
                sha256=hashlib.sha256(content).hexdigest(),
                size_bytes=len(content),
                terms="synthetic example data",
            ),
        )
    return store


class Recorder:
    """The guided form's collaborators: the workspace folder and a count of changes."""

    def __init__(self, workspace: Path | None = None) -> None:
        self.workspace = workspace
        self.changes = 0

    def view(self, language: str = "en") -> GuidedView:
        return GuidedView(language, lambda title: None, self._changed, lambda: self.workspace)

    def _changed(self) -> None:
        self.changes += 1


def _model(name: str) -> FormModel:
    return FormModel.from_text((CONFIGS / name).read_text(encoding="utf-8"), KINDS)


def _labels(view: QWidget) -> list[str]:
    return [label.text() for label in view.findChildren(QLabel)]


def _button(view: QWidget, text: str) -> QPushButton:
    return next(b for b in view.findChildren(QPushButton) if b.text() == text)


def _edit(view: GuidedView, path: FieldPath) -> QLineEdit:
    widget = view.editors[path]
    edit = widget if isinstance(widget, QLineEdit) else widget.findChild(QLineEdit)
    assert isinstance(edit, QLineEdit)
    return edit


def _cell(grid: QTableWidget, row: int, column: int) -> QTableWidgetItem:
    item = grid.item(row, column)
    assert item is not None
    return item


def _type(view: GuidedView, path: FieldPath, text: str) -> None:
    edit = _edit(view, path)
    edit.setText(text)
    edit.textEdited.emit(text)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
@pytest.mark.parametrize("language", ["en", "it"])
def test_every_example_builds_its_questions(qapp: QApplication, path: Path, language: str) -> None:
    model = FormModel.from_text(path.read_text(encoding="utf-8"), KINDS)
    view = Recorder().view(language)
    view.show_model(model, path, model)
    asked = questions(model.kind.name)
    assert {("parameters", *q.path) for q in asked} <= set(view.editors)
    if not asked:
        assert view.kind_label.text() in (
            "This analysis is set in the Advanced tab.",
            "Questa analisi si imposta nella scheda Avanzate.",
        )
    view.show_model(None)
    assert view.editors == {}


def test_percent_questions_and_example_marks(qapp: QApplication) -> None:
    recorder = Recorder()
    view = recorder.view()
    model = _model("example_future_lab.toml")
    view.show_model(model, CONFIGS / "example_future_lab.toml", _model("example_future_lab.toml"))
    assert view.kind_label.text().startswith("Values marked «example» are the example's")
    assert "Tax on capital gains  ·  example" in _labels(view)
    path = ("parameters", "plan", "capital_gains_tax")
    assert _edit(view, path).text() == "26"
    _type(view, path, "30")
    assert model.value(path) == pytest.approx(0.3)
    assert recorder.changes == 1
    _type(view, path, "high")
    assert view.message.text() != ""  # the schema check names it
    assert view.marked is view.editors[path]
    italian = Recorder().view("it")
    italian.show_model(_model("example_future_lab.toml"), None, None)
    assert _edit(italian, ("parameters", "plan", "annual_cost")).text() == "0,2"
    assert italian.kind_label.text() == ""  # no example to compare with


def test_ticking_blocks_sets_their_data(qapp: QApplication, tmp_path: Path) -> None:
    _store(tmp_path / "data")
    recorder = Recorder(tmp_path)
    view = recorder.view()
    model = _model("example_future_lab.toml")
    config = tmp_path / "configs" / "future.toml"
    view.show_model(model, config)
    assert view.data.text() == "Data: 7 files from this working folder, the newest of each."
    names = view.editors[("parameters", "blocks")]
    assert isinstance(names, BlockPicker)
    assert "Chosen (3): Developed-market equities; Euro government bonds, 10 years; Euro cash" in (
        _labels(view)
    )
    names.search.setText("us equities")  # the search stays when the form is drawn again
    us = names.items["us_equity"]
    assert us.text(0) == "US equities"
    us.setCheckState(0, Qt.CheckState.Checked)
    QCoreApplication.processEvents()
    assert model.value(("parameters", "blocks"))[-1] == "us_equity"  # type: ignore[index]
    again = view.editors[("parameters", "blocks")]
    assert isinstance(again, BlockPicker)
    assert again is not names
    assert again.search.text() == "us equities"
    assert "us_equity" in again.chosen()
    inputs = model.value(("inputs",))
    assert isinstance(inputs, dict)
    assert inputs["kf_us"].startswith("../data/raw/ken_french/F-F_Research_Data_Factors/")
    assert recorder.changes == 1
    # The currency decides the data too. Native real results need blocks in one currency
    # (note 22.2b): the files stay as they were and the panel says why.
    _type(view, ("parameters", "currency"), "native")
    inputs = model.value(("inputs",))
    assert isinstance(inputs, dict)
    assert "ecb_fx" in inputs
    assert "need blocks in one currency; got ['EUR', 'USD']" in view.data.text()
    # Dollars need the US CPI-U, which this workspace lacks; euros need no US data.
    _type(view, ("parameters", "currency"), "USD")
    assert "Missing in this working folder: CUUR0000SA0_1921_1930" in view.data.text()
    _type(view, ("parameters", "currency"), "EUR")
    # The button sets the files again on request.
    model.remove(("inputs", "hicp"))
    _button(view, "Use this working folder's data").click()
    inputs = model.value(("inputs",))
    assert isinstance(inputs, dict)
    assert "hicp" in inputs


def test_missing_data_and_problems_are_said(qapp: QApplication, tmp_path: Path) -> None:
    _store(tmp_path / "data", skip="hicp_euro_area")
    view = Recorder(tmp_path).view()
    model = _model("example_future_lab.toml")
    view.show_model(model, tmp_path / "configs" / "f.toml")
    assert "Missing in this working folder: hicp_euro_area." in view.data.text()
    model.set_text(("parameters", "currency"), _currency(model), "")
    view.rebuild()
    assert view.data.text().startswith("The data cannot be told yet: currency must be given")
    typed = _model("example_future_lab_typed.toml")
    view.show_model(typed, tmp_path / "configs" / "t.toml")
    assert view.data.text() == "This analysis reads no data files."
    shocks = _model("example_shock_lab.toml")
    view.show_model(shocks, tmp_path / "configs" / "s.toml")
    # Without a history window the shock lab reads no data (16.5), like typed assumptions ...
    assert view.data.text() == "This analysis reads no data files."
    _type(view, ("parameters", "currency"), "USD")  # sets no data files
    assert shocks.value(("inputs",)) in (None, {})
    # ... and with one it reads the blocks' files, here all in the store (no HICP: nominal).
    stress = _model("example_shock_lab_stress.toml")
    view.show_model(stress, tmp_path / "configs" / "x.toml")
    assert "Missing" not in view.data.text()
    assert view.data.text() not in ("", "This analysis reads no data files.")
    # An analysis not on block data keeps its inputs, even when asked to use the stored data.
    backtest = _model("example_backtest.toml")
    view.show_model(backtest, tmp_path / "configs" / "b.toml")
    before = backtest.value(("inputs",))
    view.use_data.click()
    assert backtest.value(("inputs",)) == before
    # A currency left blank: the data cannot be told, and the inputs are left alone.
    future = _model("example_future_lab.toml")
    view.show_model(future, tmp_path / "configs" / "f.toml")
    before = future.value(("inputs",))
    _type(view, ("parameters", "currency"), "")
    assert future.value(("inputs",)) == before
    _type(view, ("parameters", "paths"), "100")  # not a key that decides the data
    assert future.value(("parameters", "paths")) == 100


def _currency(model: FormModel):  # type: ignore[no-untyped-def]
    schema = model.kind.schema
    assert schema is not None
    return next(f for f in schema.parameters if f.key == "currency")


def test_weights_and_their_total(qapp: QApplication) -> None:
    view = Recorder().view()
    model = _model("example_history_lab_plan.toml")
    view.show_model(model, None)
    grid = view.editors[("parameters", "weights")]
    assert isinstance(grid, QTableWidget)
    assert [_cell(grid, r, 0).text() for r in range(3)] == ["50", "30", "20"]
    assert "Total: 100.0%" in _labels(view)
    _cell(grid, 0, 0).setText("40")
    assert model.value(("parameters", "weights", "jst_equity_ita")) == pytest.approx(0.4)
    assert "Total: 90.0%, not 100 %" in _labels(view)


def test_candidates_table(qapp: QApplication) -> None:
    recorder = Recorder()
    view = recorder.view()
    model = _model("example_shock_lab.toml")
    view.show_model(model, None)
    path = ("parameters", "candidates")
    grid = view.editors[path]
    assert isinstance(grid, QTableWidget)
    assert column_headers(grid) == ["balanced", "cautious"]
    assert _cell(grid, 4, 0).text() == "100.0%"  # four blocks, then the total
    assert not _cell(grid, 4, 0).flags() & Qt.ItemFlag.ItemIsEditable
    _cell(grid, 0, 0).setText("50")
    assert model.value((*path, "balanced", "developed_equity")) == pytest.approx(0.5)
    assert _cell(grid, 4, 0).text() == "90.0% (not 100 %)"
    _cell(grid, 4, 1).setText("x")  # the total row is not an input
    assert model.value((*path, "cautious")) == {
        "developed_equity": 0.3, "euro_gov_2y": 0.3, "euro_gov_10y": 0.2, "euro_cash": 0.2
    }  # fmt: skip
    # A new portfolio, then one removed.
    name = next(e for e in view.findChildren(QLineEdit) if e.placeholderText().startswith("Name"))
    _button(view, "Add portfolio").click()
    assert view.message.text() == "Type the new key first."
    name.setText("mine")
    _button(view, "Add portfolio").click()
    assert model.value((*path, "mine")) == {}
    which = next(c for c in view.findChildren(QComboBox) if c.findText("mine") >= 0)
    which.setCurrentText("balanced")
    _button(view, "Remove portfolio").click()
    assert not model.present((*path, "balanced"))


# ------------------------------------------------------------------------------ the screen
class Answers:
    """Dialog answers for the screen."""

    def __init__(self) -> None:
        self.texts: list[str] = []
        self.choice: str | None = None
        self.prompts: list[tuple[str, Sequence[str]]] = []

    def dialogs(self) -> Dialogs:
        def ask_choice(prompt: str, options: Sequence[str]) -> str | None:
            self.prompts.append((prompt, list(options)))
            return self.choice

        return Dialogs(
            pick_folder=lambda t: None, ask_text=lambda p: self.texts.pop(0),
            ask_choice=ask_choice, confirm=lambda q: True, ask_save=lambda q: "discard",
            inform=lambda m: None, open_path=lambda p: None, pick_file=lambda t: None,
            pick_save_file=lambda t, n: None,
        )  # fmt: skip


def _no_runs(config: Path) -> RunHandle:
    raise AssertionError("no run is started here")


def _screen(tmp_path: Path, answers: Answers, kinds: tuple[str, ...]) -> ExperimentScreen:
    root = tmp_path / "ws"
    (root / "configs").mkdir(parents=True)
    for name in ("example_future_lab.toml", "example_future_lab_typed.toml"):
        (root / "configs" / name).write_text((CONFIGS / name).read_text("utf-8"), "utf-8")
    workspace = WorkspaceViewModel()
    workspace.create(root)
    model = ExperimentViewModel(workspace, kinds=KINDS, kind_names=kinds)
    screen = ExperimentScreen(
        model, answers.dialogs(), "en", queue=RunQueue(_no_runs), on_queue=lambda e: None
    )
    screen.refresh()
    return screen


def test_new_from_an_example_or_an_empty_template(qapp: QApplication, tmp_path: Path) -> None:
    answers = Answers()
    screen = _screen(tmp_path, answers, ("future_lab",))
    root = tmp_path / "ws"
    answers.texts = ["mine"]
    answers.choice = "example_future_lab.toml"
    screen.new_from(choices=True)
    assert answers.prompts[-1] == (
        "Start from:",
        ["example_future_lab.toml", "example_future_lab_typed.toml",
         "an empty template (every value to fill in)"],
    )  # fmt: skip
    written = tomllib.loads((root / "configs" / "mine.toml").read_text(encoding="utf-8"))
    example = tomllib.loads((root / "configs" / "example_future_lab.toml").read_text("utf-8"))
    assert written["experiment"]["name"] == "mine"
    assert written["output"] == {"directory": "../results/mine"}  # never the example's
    assert written["parameters"] == example["parameters"]
    assert screen.tabs.currentIndex() == ExperimentScreen.FORM_TAB
    assert screen.form.left.text().startswith("11 settings still have the example's value")
    # An empty template, and no choice made.
    answers.texts = ["blank"]
    answers.choice = "an empty template (every value to fill in)"
    screen.new_from(choices=True)
    assert "FILL-IN" in (root / "configs" / "blank.toml").read_text(encoding="utf-8")
    answers.texts = ["none"]
    answers.choice = None
    screen.new_from(choices=True)
    assert not (root / "configs" / "none.toml").exists()


def test_an_example_the_form_cannot_show_marks_nothing(qapp: QApplication, tmp_path: Path) -> None:
    answers = Answers()
    screen = _screen(tmp_path, answers, ("future_lab",))
    configs = tmp_path / "ws" / "configs"
    example = configs / "example_future_lab.toml"
    example.write_text(example.read_text("utf-8").replace("[parameters]", "[parameters]\nx = 1"))
    mine = configs / "mine.toml"
    mine.write_text((configs / "example_future_lab_typed.toml").read_text("utf-8"), "utf-8")
    (configs / "example_future_lab_typed.toml").unlink()
    screen.refresh()
    screen.open_config(mine)
    assert screen.form.example is None
    assert screen.form.left.text() == ""


def test_every_kind_opens_on_the_page_and_toml_stays_toml(
    qapp: QApplication, tmp_path: Path
) -> None:
    answers = Answers()
    screen = _screen(tmp_path, answers, ("future_lab", "study_rebalancing"))
    study = tmp_path / "ws" / "configs" / "study.toml"
    study.write_text(
        (ROOT / "configs" / "studies" / "rebalancing_60_40.toml").read_text("utf-8"), "utf-8"
    )
    screen.open_config(study)
    assert screen.tabs.currentIndex() == ExperimentScreen.FORM_TAB
    assert screen.form.model is not None
    screen.open_config(tmp_path / "ws" / "configs" / "example_future_lab.toml")
    assert screen.tabs.currentIndex() == ExperimentScreen.FORM_TAB
    assert screen.form.model is not None
    screen.tabs.setCurrentIndex(ExperimentScreen.TOML_TAB)
    screen.open_config(study)  # the TOML tab stays the TOML tab
    assert screen.tabs.currentIndex() == ExperimentScreen.TOML_TAB
