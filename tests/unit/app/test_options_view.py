"""The live panel over an options strategy, and the compact cells of its legs (22.10c)."""

from __future__ import annotations

import copy
import tomllib
from collections.abc import Callable
from concurrent.futures import Future
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtWidgets import QApplication, QLabel

from frame_helpers import number
from qrlab.core.errors import ValidationError
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.option_builder import Preview, preview
from qrlab_app import options_view
from qrlab_app.controls import Choice, TextBox
from qrlab_app.form import FormModel
from qrlab_app.options_view import OptionsPanel, break_even_text, money
from qrlab_app.settings_view import SettingsView

ROOT = Path(__file__).parents[3]
EXAMPLE = ROOT / "configs" / "experiments" / "example_options_lab.toml"
CONFIG = tomllib.loads(EXAMPLE.read_text("utf-8"))
SLOW = {"name": "binomial", "steps": 20}


class Later:
    """A worker that computes when told to."""

    def __init__(self) -> None:
        self.waiting: list[tuple[Future[Preview], Callable[[], Preview]]] = []

    def __call__(self, work: Callable[[], Preview]) -> Future[Preview]:
        future: Future[Preview] = Future()
        self.waiting.append((future, work))
        return future

    def finish(self) -> None:
        future, work = self.waiting.pop(0)
        try:
            future.set_result(work())
        except Exception as exc:
            future.set_exception(exc)


def _parameters(**changes: Any) -> dict[str, Any]:
    parameters: dict[str, Any] = copy.deepcopy(CONFIG["parameters"])
    return parameters | changes


def _panel(language: str = "en", **changes: Any) -> tuple[OptionsPanel, list[Any], Later]:
    written: list[Any] = []
    later = Later()
    panel = OptionsPanel(language, lambda *a: written.append(a), submit=later)
    panel.show_parameters(_parameters(**changes), ready=True)
    return panel, written, later


def _figures(panel: OptionsPanel) -> dict[str, str]:
    rows: dict[str, str] = {}
    for line in range(panel.grid.rowCount()):
        left, right = panel.grid.itemAtPosition(line, 0), panel.grid.itemAtPosition(line, 1)
        if left is None or right is None:
            continue
        name, value = left.widget(), right.widget()
        assert isinstance(name, QLabel)
        assert isinstance(value, QLabel)
        if name is value:
            rows[f"net {len(rows)}"] = name.text()
        else:
            rows[name.text()] = value.text()
    return rows


def _view(language: str = "it") -> tuple[SettingsView, list[int]]:
    changes: list[int] = []
    view = SettingsView(language, lambda _t: None, lambda: changes.append(1), lambda: None)
    model = FormModel.from_text(EXAMPLE.read_text("utf-8"), KINDS)
    view.show_model(model, EXAMPLE, FormModel.from_text(model.to_text(), KINDS))
    return view, changes


# ------------------------------------------------------------------------------ the panel
def test_the_figures_are_those_of_the_tables(qapp: QApplication) -> None:
    panel, _, _ = _panel()
    panel.draw_now()
    found = preview(_parameters())
    shown = _figures(panel)
    cost = number(found.summary, "before_fees", "cost")
    assert shown["You pay today"] == money(cost, "en", "EUR")
    assert shown["Best result"] == "no limit"
    assert shown["Worst result"] == money(
        number(found.summary, "before_fees", "max_loss"), "en", "EUR"
    )
    assert shown["Break-even"] == break_even_text(found, "before_fees", "en")
    net = money(number(found.summary, "after_fees", "cost"), "en", "EUR")
    assert f"after fees: {net}" in shown.values()
    assert list(shown)[-1] == "Theta, per day"
    assert panel.status.text() == ""


def test_without_fees_there_is_one_figure_a_line(qapp: QApplication) -> None:
    panel, _, _ = _panel(fee=0)
    panel.draw_now()
    assert not [name for name in _figures(panel) if name.startswith("net")]
    assert "net_profit_at_horizon" not in panel.chart.lines


def test_a_premium_received_is_said_so(qapp: QApplication) -> None:
    panel, written, _ = _panel(fee=1)
    panel.shape.setCurrentIndex(panel.shape.findData("iron_condor"))
    panel.apply_shape()
    legs, held = written[-1]
    panel.show_parameters(_parameters(fee=1, legs=legs, units_held=held), ready=True)
    panel.draw_now()
    shown = _figures(panel)
    cost = preview(panel.parameters).summary["cost"].astype(float)
    assert cost["before_fees"] < cost["after_fees"] < 0
    assert shown["You receive today"] == money(-cost["before_fees"], "en", "EUR")
    assert f"after fees: {money(-cost['after_fees'], 'en', 'EUR')}" in shown.values()


def test_every_view_draws_its_numbers(qapp: QApplication) -> None:
    panel, _, _ = _panel()
    panel.draw_now()
    assert set(panel.chart.lines) == {
        "profit_at_horizon", "net_profit_at_horizon", "profit_today",
    }  # fmt: skip
    for view in ("delta", "gamma", "vega_per_point", "theta_per_day"):
        panel.views.buttons[view].click()
        assert set(panel.chart.lines) == {view}
        assert panel.pictures.currentWidget() is panel.chart
    panel.views.buttons["time"].click()
    assert panel.pictures.currentWidget() is panel.table
    found = preview(_parameters())
    assert panel.table.rowCount() == len(found.what_if_time)
    last = float(found.what_if_time.to_numpy(dtype=float)[0, -1])
    item = panel.table.item(0, panel.table.columnCount() - 1)
    assert item is not None
    assert item.text() == money(last, "en")
    panel.views.buttons["time"].click()  # the open view stays open
    assert panel.view == "time"
    assert panel.views.value() == "time"


def test_the_cursor_reads_the_chart(qapp: QApplication) -> None:
    panel, _, _ = _panel("it")
    panel.chart.point_at(90.0)  # nothing drawn yet: nothing to read
    assert panel.chart.readout.text() == ""
    panel.draw_now()
    panel.chart.point_at(100.0)
    at = number(preview(_parameters()).profile, 100.0, "profit_today")
    text = panel.chart.readout.text()
    assert text.startswith("A 100,00")
    assert f"Oggi: {money(at, 'it')}" in text


def test_a_formula_follows_the_typing(qapp: QApplication) -> None:
    panel, _, later = _panel()
    assert panel.debounce.isActive()
    assert panel.compute.isHidden()
    panel.draw_now()
    assert not panel.debounce.isActive()
    assert not later.waiting
    panel.show_parameters(_parameters(), ready=True)  # nothing changed: nothing to draw
    assert not panel.debounce.isActive()


def test_a_tree_waits_for_the_button_and_runs_apart(qapp: QApplication) -> None:
    panel, _, later = _panel(method=SLOW)
    assert not panel.debounce.isActive()
    assert not panel.compute.isHidden()
    panel.compute.click()
    assert not panel.compute.isEnabled()
    assert "Working" in panel.status.text()
    panel.start()  # one at a time
    assert len(later.waiting) == 1
    panel.poll()
    assert not panel.chart.lines  # not finished
    later.finish()
    panel.poll()
    assert panel.found is not None
    assert panel.compute.isHidden()
    assert panel.pictures.isEnabled()


def test_a_result_of_an_older_config_is_not_drawn(qapp: QApplication) -> None:
    panel, _, later = _panel(method=SLOW)
    panel.start()
    panel.show_parameters(_parameters(method=SLOW, spot=90), ready=True)
    later.finish()
    panel.poll()
    assert panel.found is None
    assert panel.compute.isEnabled()
    assert not panel.pictures.isEnabled()


def test_a_refusal_is_in_plain_words_and_greys_the_old_figures(qapp: QApplication) -> None:
    panel, _, later = _panel("it")
    panel.draw_now()
    legs = _parameters()["legs"]
    legs[0]["style"] = "american"
    panel.show_parameters(_parameters(legs=legs), ready=True)
    panel.draw_now()
    assert panel.status.text().startswith("Opzione 1: ")
    assert panel.status.property("role") == "error"
    assert not panel.pictures.isEnabled()
    panel.show_parameters(_parameters(method=SLOW, model={"name": "heston"}), ready=False)
    assert "impostazioni" in panel.status.text()
    panel.start()  # nothing to value while it is incomplete
    assert not later.waiting


def test_a_refusal_from_the_worker_is_told_and_a_bug_is_not_hidden(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    panel, _, later = _panel(method=SLOW)

    def refuse(_parameters: object) -> Preview:
        raise ValidationError("something new")

    monkeypatch.setattr(options_view, "preview", refuse)
    panel.start()
    later.finish()
    panel.poll()
    assert panel.status.text() == "Something new"

    def broken(_parameters: object) -> Preview:
        raise RuntimeError("a bug")

    monkeypatch.setattr(options_view, "preview", broken)
    panel.start()
    later.finish()
    with pytest.raises(RuntimeError, match="a bug"):
        panel.poll()


def test_the_worker_is_a_thread_of_its_own(qapp: QApplication) -> None:
    panel = OptionsPanel("en", lambda *_: None)
    panel.show_parameters(_parameters(method=SLOW), ready=True)
    panel.start()
    assert panel.future is not None
    panel.future.result(timeout=60)
    panel.poll()
    assert panel.found is not None


# ------------------------------------------------------------------------------ ready shapes
def test_a_shape_asks_only_what_it_uses(qapp: QApplication) -> None:
    panel, written, _ = _panel()
    assert all(field.isHidden() for field in panel.fields.values())
    assert panel.apply_button.isHidden()
    panel.shape.setCurrentIndex(panel.shape.findData("calendar"))
    assert panel.fields["width"].isHidden()
    assert not panel.fields["far"].isHidden()
    panel.shape.setCurrentIndex(panel.shape.findData("collar"))
    assert panel.fields["far"].isHidden()
    panel.width_box.edit.setText("5")
    panel.many_box.edit.setText("2")
    panel.apply_shape()
    legs, held = written[-1]
    assert [leg["strike"]["value"] for leg in legs] == [0.95, 1.05]
    assert held == 200  # two options on 100 units each


@pytest.mark.parametrize(
    ("box", "text"), [("width_box", "x"), ("width_box", "0"), ("days_box", ""), ("many_box", "-1")]
)
def test_a_shape_with_a_wrong_number_is_not_written(
    qapp: QApplication, box: str, text: str
) -> None:
    panel, written, _ = _panel()
    panel.shape.setCurrentIndex(panel.shape.findData("collar"))
    getattr(panel, box).edit.setText(text)
    panel.apply_shape()
    assert not written
    assert panel.status.property("role") == "error"


def test_futures_are_not_offered_shapes_with_the_underlying(qapp: QApplication) -> None:
    panel, _, _ = _panel()
    panel.shape.setCurrentIndex(panel.shape.findData("collar"))
    panel.show_parameters(_parameters(model={"name": "black76", "volatility": 0.2}), ready=True)
    assert panel.shape.findData("collar") == -1
    assert panel.shape.value() == ""
    assert panel.shape.findData("straddle") > 0


# ------------------------------------------------------------------------------ in the page
def test_a_shape_is_written_in_the_form_and_undone(qapp: QApplication) -> None:
    view, changes = _view()
    assert view.options is not None
    before = view.model.to_config()  # type: ignore[union-attr]
    view.options.shape.setCurrentIndex(view.options.shape.findData("straddle"))
    view.options.apply_shape()
    model = view.model
    assert model is not None
    assert len(model.value(("parameters", "legs"))) == 2  # type: ignore[arg-type]
    assert model.value(("parameters", "units_held")) == 0
    assert view.marked is None
    assert changes
    view.undo()
    assert model.to_config() == before


def test_swapping_sides_is_written_in_the_form(qapp: QApplication) -> None:
    view, _ = _view()
    assert view.options is not None
    view.options.reverse()
    model = view.model
    assert model is not None
    legs: Any = model.value(("parameters", "legs"))
    assert [leg["side"] for leg in legs] == ["sell", "buy", "sell"]
    assert model.value(("parameters", "units_held")) == -100


def test_the_panel_is_only_on_the_options_lab(qapp: QApplication) -> None:
    view, _ = _view()
    assert view.options is not None
    assert not view.options.isHidden()
    assert not view.strategy_card.isHidden()
    other = ROOT / "configs" / "experiments" / "example_option_pricing.toml"
    view.show_model(FormModel.from_text(other.read_text("utf-8"), KINDS), other)
    assert view.options.isHidden()
    assert view.strategy_card.isHidden()


def test_a_strike_stands_in_one_cell_and_changes_way_without_moving(qapp: QApplication) -> None:
    view, _ = _view()
    strike = ("parameters", "legs", 2, "strike")
    model = view.model
    assert model is not None
    how = view.editors[(*strike, "as")]
    assert isinstance(how, Choice)
    how.setCurrentIndex(how.findData("percent"))
    assert model.value(strike) == {"as": "percent", "value": 1.15}
    box = view.editors[(*strike, "value")]
    assert isinstance(box, TextBox)
    assert box.edit.text() == "115"
    expiry = ("parameters", "legs", 2, "expiry")
    how = view.editors[(*expiry, "as")]
    assert isinstance(how, Choice)
    how.setCurrentIndex(how.findData("days"))
    assert model.value(expiry) == {"as": "days", "days": 274}
    assert date(2026, 12, 17).toordinal() + 274 == date(2027, 9, 17).toordinal()


def test_an_options_own_volatility_comes_and_goes(qapp: QApplication) -> None:
    view, _ = _view()
    path = ("parameters", "legs", 1, "volatility")
    model = view.model
    assert model is not None
    how = view.editors[(*path, "as")]
    assert isinstance(how, Choice)
    assert how.currentText() == "Del modello"
    how.setCurrentIndex(how.findData("typed"))
    assert model.value(path) == {"as": "typed", "value": 0.22}
    how = view.editors[(*path, "as")]
    assert isinstance(how, Choice)
    how.setCurrentIndex(0)
    assert model.value(path) is None
    assert view.marked is None


def test_what_cannot_be_converted_is_left_empty_and_marked(qapp: QApplication) -> None:
    view, _ = _view()
    model = view.model
    assert model is not None
    model.put(("parameters", "spot"), None)
    path = ("parameters", "legs", 2, "strike")
    how = view.editors[(*path, "as")]
    assert isinstance(how, Choice)
    how.setCurrentIndex(how.findData("delta"))
    assert model.value(path) == {"as": "delta"}
    assert view.marked is not None


def test_a_new_option_starts_as_a_copy_of_the_last(qapp: QApplication) -> None:
    view, _ = _view()
    model = view.model
    assert model is not None
    legs = ("parameters", "legs")
    view.adders[legs].click()  # type: ignore[attr-defined]
    records: Any = model.value(legs)
    assert len(records) == 4
    assert records[3] == records[2]
    assert view.marked is None
    model.put(legs, [])
    view.rebuild()
    view.adders[legs].click()  # type: ignore[attr-defined]
    assert model.value(legs) == [{}]
