"""The settings page: every analysis on one page, the same config underneath (22.10a)."""

from __future__ import annotations

import copy
import tomllib
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pytest
from PySide6.QtCore import QDate
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QWidget

from qrlab.experiments.kinds import KINDS
from qrlab.experiments.schema import Field, FieldKind, Help
from qrlab_app.controls import (
    Chips,
    Choice,
    DateBox,
    Flow,
    IntegerBox,
    Segments,
    Switch,
    TextBox,
    Ticks,
)
from qrlab_app.form import FieldPath, FormModel
from qrlab_app.form_text import problem_text, read_scalar, shown_scalar, value_summary
from qrlab_app.presets import list_presets, preset_path
from qrlab_app.settings_view import SettingsView, _first_sentence
from qrlab_app.viewmodels import AppError

ROOT = Path(__file__).parents[3]
CONFIGS = ROOT / "configs" / "experiments"
EXAMPLES = sorted(CONFIGS.glob("example_*.toml"))


def _model(name: str) -> FormModel:
    return FormModel.from_text((CONFIGS / name).read_text("utf-8"), KINDS)


class Page:
    """A page with a fake user around it."""

    def __init__(self, workspace: Path | None = None) -> None:
        self.changes = 0
        self.file: Path | None = None
        self.answer: str | None = None
        self.agrees = True
        self.workspace = workspace

    def view(self, name: str, language: str = "it", **options: object) -> SettingsView:
        view = SettingsView(
            language, lambda _t: self.file, self._changed, lambda: self.workspace,
            ask_text=lambda _p: self.answer, confirm=lambda _q: self.agrees,
            **options,  # type: ignore[arg-type]
        )  # fmt: skip
        view.show_model(_model(name), CONFIGS / name, _model(name))
        return view

    def _changed(self) -> None:
        self.changes += 1


@pytest.fixture
def page(qapp: QApplication) -> Iterator[Page]:
    yield Page()
    qapp.processEvents()


def _edit(view: SettingsView, *path: str | int) -> QLineEdit:
    widget = view.editors[path]
    if isinstance(widget, QLineEdit):
        return widget
    assert isinstance(widget, TextBox)
    return widget.edit


def _type(view: SettingsView, text: str, *path: str | int) -> None:
    edit = _edit(view, *path)
    edit.setText(text)
    edit.textEdited.emit(text)


def _value(view: SettingsView, *path: str | int) -> object:
    assert view.model is not None
    return view.model.value(path)


def _wrong(view: SettingsView) -> FieldPath | None:
    return None if view.marked is None else view.marked.path


def _shown(view: SettingsView, *path: str | int) -> bool:
    row = next(r for r in view.rows if r.path == path)
    return not row.widget.isHidden()


# ------------------------------------------------------------------------------ every analysis
@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
@pytest.mark.parametrize("language", ["en", "it"])
def test_every_example_survives_the_page(page: Page, path: Path, language: str) -> None:
    """Shown, then typed again box by box, a config holds the same values."""
    view = page.view(path.name, language)
    before = _model(path.name).to_config()
    assert view.model is not None
    assert view.model.to_config() == before
    assert _wrong(view) is None, view.message.text()
    typed = 0
    for widget in list(view.editors.values()):
        boxes = [widget.edit] if isinstance(widget, TextBox) else []
        boxes += [widget] if isinstance(widget, QLineEdit) else []
        for box in boxes:
            box.textEdited.emit(box.text())
            typed += 1
        if isinstance(widget, Segments):
            widget.changed.emit()
    assert typed > 5
    assert view.model.to_config() == before
    assert not [r for r in view.rows if r.path == r.keys and r.name is not None and not r.title]


def test_every_value_of_every_example_has_a_control(page: Page) -> None:
    for path in EXAMPLES:
        view = page.view(path.name)
        view._toggle_files()
        assert view.model is not None
        for found in _leaves(view.model.to_config(), ()):
            if found != ("experiment", "kind"):
                assert any(found[:n] in view.editors for n in range(2, len(found) + 1)), found


def _leaves(value: object, path: FieldPath) -> Iterator[FieldPath]:
    if isinstance(value, dict):
        for key, inner in value.items():
            yield from _leaves(inner, (*path, key))
    else:
        yield path


# ------------------------------------------------------------------------------ values
def test_percentages_dates_and_numbers_as_written_in_italian(page: Page) -> None:
    view = page.view("example_future_lab.toml")
    tax = ("parameters", "plan", "capital_gains_tax")
    assert _edit(view, *tax).text() == "26"
    _type(view, "12,5", *tax)
    assert _value(view, *tax) == 0.125
    start = ("parameters", "start")
    assert _edit(view, *start).text() == "31/12/2026"
    _type(view, "1/2/2027", *start)
    assert _value(view, *start) == date(2027, 2, 1)
    _type(view, "31/2/2027", *start)  # no such day: kept as typed, and said next to the box
    assert _value(view, *start) == "31/2/2027"
    assert _wrong(view) is not None
    assert _wrong(view) == start
    assert view.marked is not None
    assert view.marked.problem.text() == "scrivi una data, come 31/12/2026"
    assert view.message.text() == "Primo giorno della proiezione: scrivi una data, come 31/12/2026"
    _type(view, "2027-02-01", *start)  # the config's own way is read too
    assert _wrong(view) is None
    assert view.state.text() == "Le impostazioni sono complete."


def test_the_calendar_and_the_steppers(page: Page) -> None:
    view = page.view("example_future_lab.toml")
    box = view.editors[("parameters", "start")]
    assert isinstance(box, DateBox)
    menu = box.open()
    assert box.calendar.selectedDate() == QDate(2026, 12, 31)
    box.calendar.clicked.emit(QDate(2027, 3, 5))
    menu.close()
    assert box.edit.text() == "05/03/2027"
    assert _value(view, "parameters", "start") == date(2027, 3, 5)
    paths = view.editors[("parameters", "paths")]
    assert isinstance(paths, IntegerBox)
    paths.plus.click()
    assert _value(view, "parameters", "paths") == 2001
    seed = view.editors[("experiment", "seed")]
    assert isinstance(seed, IntegerBox)
    _type(view, "0", "experiment", "seed")
    seed.minus.click()  # the least allowed
    assert _value(view, "experiment", "seed") == 0


def test_a_blank_box_is_a_setting_not_given(page: Page) -> None:
    view = page.view("example_future_lab.toml")
    _type(view, "", "parameters", "plan", "rebalance_band")
    assert _wrong(view) is None
    _type(view, "", "parameters", "paths")
    assert _wrong(view) is not None
    assert view.message.text() == "Da compilare: Futuri simulati"
    view.go_button.click()
    assert view.about_title.text() == "Futuri simulati"


def test_buttons_lists_and_switches(page: Page) -> None:
    view = page.view("example_future_lab.toml")
    timing = view.editors[("parameters", "plan", "flow_timing")]
    assert isinstance(timing, Segments)
    assert timing.value() == "start"
    timing.buttons["end"].click()
    assert _value(view, "parameters", "plan", "flow_timing") == "end"
    timing.buttons["end"].click()  # a second click clears it: never a silent default
    assert _value(view, "parameters", "plan", "flow_timing") is None
    currency = view.editors[("parameters", "currency")]
    assert isinstance(currency, Choice)
    currency.setCurrentIndex(currency.findData("USD"))
    assert _value(view, "parameters", "currency") == "USD"

    other = page.view("example_backtest.toml")
    losses = other.editors[("parameters", "losses")]
    assert isinstance(losses, Switch)
    losses.setChecked(True)
    assert _value(other, "parameters", "losses") == {}
    switch = other.editors[("parameters", "losses")]
    assert isinstance(switch, Switch)
    funds = other.editors[("parameters", "losses", "fund_assets")]  # the file's columns
    assert isinstance(funds, Ticks)
    funds.buttons["bonds"].click()
    funds.buttons["cash"].click()
    funds.buttons["bonds"].click()
    assert _value(other, "parameters", "losses", "fund_assets") == ["cash"]
    switch.setChecked(False)
    assert _value(other, "parameters", "losses") is None


def test_chips(page: Page) -> None:
    view = page.view("example_future_lab.toml")
    path = ("parameters", "percentiles")
    chips = view.editors[path]
    assert isinstance(chips, Chips)
    chips.crosses[0].click()
    assert _value(view, *path) == [25, 50, 75, 95]
    added = view.editors[path]
    assert isinstance(added, Chips)
    added.add_button.click()
    assert _value(view, *path) == [25, 50, 75, 95, ""]
    assert _wrong(view) is not None  # an empty chip is not a value
    _type(view, "99", *path, 4)
    assert _value(view, *path) == [25, 50, 75, 95, 99]
    assert _wrong(view) is None


def test_the_method_decides_the_settings_shown(page: Page) -> None:
    view = page.view("example_backtest.toml")
    name = view.editors[("parameters", "strategy", "name")]
    assert isinstance(name, Choice)
    others = [name.itemData(i) for i in range(name.count())]
    assert "walk_forward" in others
    name.setCurrentIndex(name.findData("buy_and_hold"))
    assert _value(view, "parameters", "strategy") == {"name": "buy_and_hold"}
    assert ("parameters", "strategy", "min_train") not in view.editors
    view.undo()
    assert _value(view, "parameters", "strategy", "min_train") == 36


# ------------------------------------------------------------------------------ tables
def test_a_backtest_names_what_it_holds(page: Page) -> None:
    view = page.view("example_backtest_lab.toml")
    top = "parameters"
    shelter = view.editors[(top, "strategies", "calm", "defensive")]
    assert isinstance(shelter, Choice)
    assert shelter.currentText() == "Liquidità in euro"
    chosen = view.editors[(top, "strategies", "strongest", "blocks")]
    assert isinstance(chosen, Ticks)
    assert chosen.values() == ["developed_equity", "us_equity", "euro_gov_10y"]
    # a strategy keeps the name it was given, whatever else that name means
    titles = {row.title for row in view.rows}
    assert {"calm", "trend", "strongest", "least_risk"} <= titles
    texts = {label.text() for label in view.findChildren(QLabel)}
    assert any(text.startswith("Il tuo mix si riduce") for text in texts)  # what the rule does
    # a cost for some blocks: a line for each, blank for the others
    assert (top, "costs", "by_block", "us_equity") in view.editors
    _type(view, "0,3", top, "costs", "by_block", "us_equity")
    assert view.model is not None
    assert view.model.value((top, "costs", "by_block")) == {"us_equity": 0.003}
    # the limits of a class are picked among the classes there are
    adder = view.adders[(top, "limits", "classes")].findChild(Choice)
    assert adder is not None
    assert [adder.itemData(i) for i in range(1, adder.count())] == [
        "equity", "government_bond", "cash"]  # fmt: skip


def test_the_grid_shows_the_numbers_its_strategy_has(page: Page) -> None:
    view = page.view("example_backtest_lab.toml")
    grid = ("parameters", "validation", "grid")
    assert (*grid, "lookback") in view.editors
    assert (*grid, "target") not in view.editors
    picked = view.editors[(*grid, "strategy")]
    assert isinstance(picked, Segments | Choice)
    view._set_text((*grid, "strategy"), _spec(view, "strategy"), "calm", entry=False)
    QApplication.processEvents()
    assert (*grid, "target") in view.editors
    assert (*grid, "shrinkage") not in view.editors
    assert (*grid, "hold") in view.editors  # it has values typed before: they stay in sight


def _spec(view: SettingsView, key: str) -> Field:
    return next(row.spec for row in view.rows if row.path[-1] == key)


def test_an_own_series_can_be_held(page: Page) -> None:
    view = page.view("example_backtest_lab.toml")
    assert view.model is not None
    view.model.put(("parameters", "own_series"), {"oro": {"asset_class": "gold"}})
    view.rebuild()
    shelter = view.editors[("parameters", "strategies", "calm", "defensive")]
    assert isinstance(shelter, Choice)
    assert "oro" in [shelter.itemData(i) for i in range(shelter.count())]
    adder = view.adders[("parameters", "limits", "classes")].findChild(Choice)
    assert adder is not None
    assert "gold" in [adder.itemData(i) for i in range(adder.count())]


def test_the_weights_follow_the_own_series_without_a_returns_file(page: Page) -> None:
    """Design note 22.5: the risk report built from price files weighs the own series."""
    view = page.view("example_risk_report_prices.toml")
    weights = [p for p in view.editors if p[:2] == ("parameters", "weights") and len(p) == 3]
    assert sorted(p[2] for p in weights) == ["europe", "world"]
    assert ("parameters", "prices", "repeated_prices") in view.editors


@pytest.mark.parametrize(
    ("text", "first"),
    [
        ("One thing. Another.", "One thing."),
        ("The block held when out, e.g. cash. Required.", "The block held when out, e.g. cash."),
        ("A share of 2.5 points", "A share of 2.5 points"),
        ("", ""),
    ],
)
def test_the_first_sentence_of_a_help_text(text: str, first: str) -> None:
    assert _first_sentence(text) == first


def test_records_are_added_and_removed(page: Page) -> None:
    view = page.view("example_option_pricing.toml")
    path = ("parameters", "contracts")
    contracts = copy.deepcopy(_value(view, *path))
    assert isinstance(contracts, list)
    count = len(contracts)
    view.adders[path].click()  # type: ignore[attr-defined]
    assert _value(view, *path, count) == {}
    assert _wrong(view) is not None
    assert (_wrong(view) or ())[:3] == (*path, count)
    _type(view, "4.300,5", *path, count, "strike")  # two marks: not a number this page guesses
    assert _value(view, *path, count, "strike") == "4.300,5"
    _type(view, "4300,5", *path, count, "strike")
    assert _value(view, *path, count, "strike") == 4300.5
    view.undo()
    view.undo()
    assert _value(view, *path) == contracts


def test_portfolios_side_by_side(page: Page) -> None:
    view = page.view("example_future_lab.toml")
    path = ("parameters", "candidates")
    assert view.totals[(*path, "balanced")].text() == "100,0 %"
    _type(view, "50", *path, "balanced", "developed_equity")
    assert view.totals[(*path, "balanced")].text() == "90,0 %"
    assert view.totals[(*path, "balanced")].property("state") == "off"
    _type(view, "10", *path, "balanced", "euro_cash")
    assert view.totals[(*path, "balanced")].property("state") == ""
    _type(view, "", *path, "balanced", "euro_cash")  # a weight not given is not in the file
    assert _value(view, *path, "balanced") == {"developed_equity": 0.5, "euro_gov_10y": 0.4}
    typed = view.adders[path].findChild(QLineEdit)
    assert typed is not None
    typed.setText("growth")
    typed.returnPressed.emit()
    assert "growth" in view.message.text()  # there already: said, nothing changed
    typed.setText("new")
    typed.returnPressed.emit()
    assert _value(view, *path, "new") == {}


def test_a_correlation_is_typed_once(page: Page) -> None:
    view = page.view("example_projection.toml")
    path = ("parameters", "correlation")
    assert not _edit(view, *path, 0, 0).isEnabled()  # 1 by definition
    _type(view, "0,35", *path, 0, 1)
    assert _value(view, *path) == [[1.0, 0.35], [0.35, 1.0]]
    assert _edit(view, *path, 1, 0).text() == "0,35"


# ------------------------------------------------------------------------------ changes
def test_changed_reset_undo_and_search(page: Page) -> None:
    view = page.view("example_future_lab.toml")
    path = ("parameters", "plan", "annual_cost")
    row = next(r for r in view.rows if r.path == path)
    assert row.reset is not None
    assert row.reset.isHidden()
    _type(view, "0,5", *path)
    _type(view, "0,55", *path)
    assert not row.reset.isHidden()
    assert view.folds[row.section].count.text() == "1 modificate"
    view.changed_only.setChecked(True)
    assert _shown(view, *path)
    assert not _shown(view, "parameters", "plan", "wealth_tax")
    assert not _shown(view, "parameters", "paths")
    view.changed_only.setChecked(False)
    view.undo()  # the letters typed in one box are one change
    assert _value(view, *path) == 0.002
    assert not view.undo_button.isEnabled()
    _type(view, "0,9", *path)
    view._reset(path)
    assert _value(view, *path) == 0.002
    view.search.setText("plusvalenze")
    assert _shown(view, "parameters", "plan", "capital_gains_tax")
    assert not _shown(view, "parameters", "plan", "annual_cost")
    assert not _shown(view, "parameters", "paths")
    assert view.found.text().endswith("trovate")
    view.search.setText("wealth")  # the other language finds it too
    assert _shown(view, "parameters", "plan", "initial_wealth")
    view.search.clear()
    assert _shown(view, "parameters", "paths")


def test_the_values_left_from_the_example_are_counted(page: Page, tmp_path: Path) -> None:
    view = page.view("example_backtest.toml")
    assert view.left.text() == ""  # the example itself
    view.show_model(_model("example_backtest.toml"), tmp_path / "mine.toml",
                    _model("example_backtest.toml"))  # fmt: skip
    count = int(view.left.text().split()[0])
    _type(view, "2", "parameters", "execution_lag")
    assert int(view.left.text().split()[0]) == count - 1


def test_the_panel_says_what_will_run(page: Page) -> None:
    view = page.view("example_backtest.toml")
    texts = [x.text() for x in view.run_card.findChildren(QLabel)]
    assert "36 su 120" in texts
    _type(view, "130", "parameters", "strategy", "min_train")
    texts = [x.text() for x in view.run_card.findChildren(QLabel) if not x.isHidden()]
    assert "130 su 120" in texts


def test_presets(page: Page, tmp_path: Path) -> None:
    page.workspace = tmp_path
    view = page.view("example_backtest.toml")
    _type(view, "5", "parameters", "execution_lag")
    page.answer = "Costi alti"
    view.save_preset()
    assert list_presets(tmp_path, "backtest") == ["Costi-alti"]
    saved = preset_path(tmp_path, "backtest", "Costi alti")
    assert "asset_returns" not in saved.read_text("utf-8")  # the settings, not the files
    other = page.view("example_backtest.toml")
    other.use_preset("Costi-alti")
    assert _value(other, "parameters", "execution_lag") == 5
    assert _value(other, "inputs") == _value(view, "inputs")
    other.undo()
    assert _value(other, "parameters", "execution_lag") == 1
    page.agrees = False  # not replaced without a yes
    _type(view, "7", "parameters", "execution_lag")
    view.save_preset()
    assert tomllib.loads(saved.read_text("utf-8"))["parameters"]["execution_lag"] == 5
    saved.write_text("kind = 'projection'\n[parameters]\n", "utf-8")
    other.use_preset("Costi-alti")
    assert "Costi-alti" in other.message.text()
    assert _value(other, "parameters", "execution_lag") == 1
    page.answer = "***"
    view.save_preset()
    assert list_presets(tmp_path, "backtest") == ["Costi-alti"]
    view._fill_presets()
    assert [a.text() for a in view.preset_menu.actions()][-1] == "Usa: Costi-alti"
    with pytest.raises(AppError):
        preset_path(tmp_path, "backtest", "")


def test_files_by_name(page: Page) -> None:
    view = page.view("example_backtest.toml")
    path = ("inputs", "returns")
    about = view._file_text(path)
    assert about == "asset_returns.csv: 4 attivi, dal 31/01/2016 al 31/12/2025"
    _type(view, "gone.csv", *path)
    assert view._file_text(path) == "gone.csv: non trovato"
    _type(view, "", *path)
    assert view._file_text(path) == "Nessun file scelto"


def test_only_the_parameters_for_a_project(page: Page) -> None:
    view = page.view("example_future_lab.toml", skip=frozenset({"blocks"}), whole=False)
    assert {str(p[0]) for p in view.editors} == {"parameters"}
    assert ("parameters", "blocks") not in view.editors
    assert view.side.isHidden()
    view.show_model(None)
    assert view.editors == {}
    assert view.message.text() == ""


# ------------------------------------------------------------------------------ the texts
def _field(kind: FieldKind, **more: object) -> Field:
    return Field("x", kind, Help("x", "x"), **more)  # type: ignore[arg-type]


def test_how_values_are_read_and_shown() -> None:
    number = _field(FieldKind.NUMBER)
    assert shown_scalar(("x",), number, 4200.0, "it") == "4200"
    assert shown_scalar(("x",), number, 0.5, "it") == "0,5"
    assert shown_scalar(("x",), number, 0.5, "en") == "0.5"
    assert read_scalar(("x",), number, " 0,5 ", "it") == "0.5"
    assert read_scalar(("x",), number, "0,5", "en") == "0,5"  # not how English writes it
    assert read_scalar(("x",), number, "1.000,5", "it") == "1.000,5"
    share = _field(FieldKind.NUMBER, unit="fraction")
    assert read_scalar(("x",), share, "26", "it") == "0.26"
    assert read_scalar(("x",), share, "much", "it") == "much"
    day = _field(FieldKind.DATE)
    assert read_scalar(("x",), day, "5/3/2027", "it") == "2027-03-05"
    assert read_scalar(("x",), day, "5/3/2027", "en") == "5/3/2027"  # day or month first?
    many = _field(FieldKind.LIST, item=number)
    assert value_summary(("x",), many, [1, 2, 3, 4, 5, 6], "en") == "1, 2, 3, 4 +2"
    assert value_summary(("x",), number, None, "en") == ""


def test_a_range_is_said_as_the_box_is_written() -> None:
    share = _field(FieldKind.NUMBER, unit="fraction", minimum=0.0, maximum=1.0)
    section = Field("parameters", FieldKind.TABLE, Help("x", "x"), fields=(share,))
    message = "[parameters.x]: a value >= 0 and <= 1 is required, got 3"
    told = problem_text(message, "backtest", ("parameters", "x"), section, "en")
    assert told == "it must be ≥ 0 %, ≤ 100 %"
    odd = "[parameters.x]: something new"  # never hidden
    assert problem_text(odd, "backtest", ("parameters", "x"), section, "en") == odd


def test_the_wrapping_layout(qapp: QApplication) -> None:
    box = QWidget()
    flow = Flow(box, spacing=10)
    for _ in range(3):
        cell = QWidget()
        cell.setFixedSize(50, 20)
        flow.addWidget(cell)
    assert flow.heightForWidth(170) == 20  # 3 x 50 + 2 x 10
    assert flow.heightForWidth(169) == 50  # two lines
    assert flow.heightForWidth(50) == 80
    assert flow.sizeHint().width() == 170


def test_a_period_says_its_unit_and_the_flows_their_sums(page: Page) -> None:
    """Regression (22.12, B10): a period was a month for monthly blocks, and nothing said so."""
    view = page.view("example_future_lab.toml")
    path = ("parameters", "flows")
    # By hand: 500 a month for periods 0..239 is 240 payments, 120,000 EUR.
    total = view.totals[path].text()
    for part in ("120.000", "EUR", "240", "mesi"):
        assert part in total, total
    heads = [w.text() for w in view.findChildren(QLabel) if w.property("role") == "column_head"]
    assert any(h.endswith("(mesi)") for h in heads), heads
    assert not any("(periodi)" in h for h in heads), heads
    # A withdrawal is said apart; a flow typed half-way says nothing yet.
    _type(view, "1000", *path, 0, "amount")
    assert "240.000" in view.totals[path].text()
    _type(view, "300", *path, 0, "first")  # after its last: not a plan yet
    assert view.totals[path].text() == ""


LOTS = """
[parameters.tax]
country = "custom"
description = "Example rules"
gains_rate = 0.2
income_rate = 0.2
losses = "netted"
loss_carry_years = 3
exempt_after_months = 0
gains_allowance = 0
wealth_tax_rate = 0.0
cost_basis = "specific"

[parameters.tax.lots.S1]
B1 = "40"
B2 = "80"
"""

TAX = """
[parameters.tax]
country = "it"
regime = "amministrato"
public_share = {}

[parameters.tax.custody."Conto A"]
where = "italy"
statements = "year"
cash = { bank = "Banca A", statements = "quarter" }

[parameters.tax.custody."Conto B"]
where = "abroad"
share = 0.5
cash = { bank = "Broker B" }
foreign_wealth_tax = { 2025 = 12.3 }

"""


@pytest.mark.parametrize("language", ["it", "en"])
def test_the_lots_of_a_sale_on_the_page(page: Page, language: str) -> None:
    """The units each sale takes of each purchase (design note 20.5)."""
    name = "example_portfolio_report.toml"
    text = (CONFIGS / name).read_text("utf-8").replace("[output]", LOTS + "[output]")
    view = page.view(name, language)
    view.show_model(FormModel.from_text(text, KINDS), CONFIGS / name, None)
    assert _wrong(view) is None, view.message.text()
    assert view.model is not None
    assert view.model.to_config() == FormModel.from_text(text, KINDS).to_config()
    lots = ("parameters", "tax", "lots")
    _type(view, "50", *lots, "S1", "B1")
    assert _value(view, *lots, "S1") == {"B1": "50", "B2": "80"}
    assert _wrong(view) is None, view.message.text()
    titles = {r.path: r.title for r in view.rows}
    assert titles[lots] == {"it": "Lotti di ogni vendita", "en": "Lots of each sale"}[language]


@pytest.mark.parametrize("language", ["it", "en"])
def test_the_italian_taxes_on_the_page(page: Page, language: str) -> None:
    """Where each account is held, its cash and the foreign credit (design note 20.1)."""
    name = "example_portfolio_report.toml"
    text = (CONFIGS / name).read_text("utf-8").replace("[output]", TAX + "[output]")
    view = page.view(name, language)
    view.show_model(FormModel.from_text(text, KINDS), CONFIGS / name, None)
    assert _wrong(view) is None, view.message.text()
    before = FormModel.from_text(text, KINDS).to_config()
    assert view.model is not None
    assert view.model.to_config() == before
    custody = ("parameters", "tax", "custody")
    credit = (*custody, "Conto B", "foreign_wealth_tax", "2025")
    _type(view, "15,5" if language == "it" else "15.5", *credit)
    assert _value(view, *credit) == 15.5
    _type(view, "Banca C", *custody, "Conto A", "cash", "bank")
    assert _value(view, *custody, "Conto A", "cash") == {"bank": "Banca C", "statements": "quarter"}
    assert _wrong(view) is None, view.message.text()
    titles = {r.path: r.title for r in view.rows}
    wanted = {"it": "Banca", "en": "Bank"}[language]
    assert titles[(*custody, "Conto A", "cash", "bank")] == wanted


# ------------------------------------------------------------------------- the explain lab (22.19)
def test_a_question_turned_on_starts_from_the_examples(page: Page) -> None:
    view = page.view("example_explain_lab.toml")
    for part in ("attribution", "difference"):
        switch = view.editors[("parameters", part)]
        assert isinstance(switch, Switch)
        switch.setChecked(True)
    assert _value(view, "parameters", "attribution") == {}  # nothing to choose
    wanted = {"block_length": 6, "hac_lags": 6, "resamples": 4999}
    assert _value(view, "parameters", "difference") == wanted
    assert _value(view, "experiment", "seed") == 1
    assert _wrong(view) is None
    # What the user typed is never replaced
    _type(view, "3", "parameters", "difference", "block_length")
    _type(view, "9", "experiment", "seed")
    for on in (False, True):
        switch = view.editors[("parameters", "difference")]
        assert isinstance(switch, Switch)
        switch.setChecked(on)
    assert _value(view, "experiment", "seed") == 9
    shares = page.view("example_explain_lab_luck.toml")
    switch = shares.editors[("parameters", "factors")]
    assert isinstance(switch, Switch)
    switch.setChecked(True)
    assert _value(shares, "parameters", "factors", "region") == "developed"


def test_the_reference_is_typed_block_by_block_and_cash_is_offered(page: Page) -> None:
    view = page.view("example_explain_lab_luck.toml")
    path = ("parameters", "reference")
    assert view.totals[path].text() == "Totale: 100,0 %"
    _type(view, "10", *path, "us_equity")  # a chosen block the reference does not hold yet
    assert _value(view, *path) == {"developed_equity": 0.6, "euro_gov_10y": 0.4, "us_equity": 0.1}
    assert view.totals[path].property("state") == "off"
    cash = view.editors[("parameters", "risk_free")]
    assert isinstance(cash, Segments)
    assert list(cash.buttons) == ["euro_cash"]  # not the yearly ones, nor another currency's


def test_a_real_portfolio_s_form(page: Page) -> None:
    """The explanation of a real portfolio (22.19b): its cash, its reference and its files."""
    view = page.view("example_explain_portfolio.toml")
    cash = view.editors["parameters", "risk_free"]
    assert isinstance(cash, Segments)
    assert list(cash.buttons) == ["euro_cash"]
    weights = "parameters", "reference", "weights"
    pick = view.adders[weights].findChild(Choice)
    assert pick is not None  # any monthly block, not a name to type
    assert view.adders[weights].findChild(QLineEdit) is None
    names = [r.title for r in view.rows if r.path[:2] == ("inputs", "market_data")]
    assert any("\N{EURO SIGN}STR" in text for text in names)  # the source, not its code
    assert "estr" not in names
