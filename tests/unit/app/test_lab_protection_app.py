"""Protected sleeves on the Lab screen (design note 17.7c, step 17.7d, Proposal E).

The screen only writes the project's ``[protection]`` table and the weights; the library checks
them and computes everything (``tests/unit/experiments/test_lab_project_protection.py``).
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import tomli_w
from PySide6.QtWidgets import QApplication, QLabel

from app_helpers import nerd
from qrlab.experiments import run_experiment
from qrlab.experiments.guided import block_facts
from qrlab.experiments.kinds import KINDS
from qrlab_app.lab import MAX_SLEEVES, LabViewModel
from qrlab_app.lab_screen import SleeveDialog
from qrlab_app.main_window import MainWindow
from qrlab_app.runs import Outcome
from qrlab_app.viewmodels import AppError, HomeViewModel, SettingsViewModel, WorkspaceViewModel
from qrlab_app.widgets import Dialogs
from table_helpers import row_headers

ROOT = Path(__file__).parents[3]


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
    """Answers the dialogs: a folder, and the choice in a list."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.choice: str | None = None

    def dialogs(self) -> Dialogs:
        return Dialogs(
            pick_folder=lambda t: self.folder, ask_text=lambda p: None,
            ask_choice=lambda prompt, options: self.choice, confirm=lambda q: True,
            ask_save=lambda q: "save", inform=lambda m: None, open_path=lambda p: None,
            pick_file=lambda t: None, pick_save_file=lambda t, n: None,
        )  # fmt: skip


NOW = datetime(2026, 11, 30, 12, tzinfo=UTC)
PROTECTED = ROOT / "examples" / "lab" / "example-protection.qrlab"
PUT: dict[str, Any] = {
    "block": "developed_equity",
    "strategy": "put",
    "put_strike": 0.9,
    "roll_every": 3,
    "volatility": {"rule": "scaled", "ratio": 1.2, "window": 36},
    "skew": 0.15,
    "spread_points": 1.0,
    "rate": {"source": "euro_cash"},
}
COLLAR: dict[str, Any] = {
    "block": "euro_gov_10y",
    "strategy": "collar",
    "put_strike": 0.95,
    "roll_every": 6,
    "volatility": {"rule": "constant", "value": 0.18},
    "skew": 0.0,
    "spread_points": 0.5,
    "rate": {"source": "fixed", "value": 0.02},
    "call_strike": 1.1,
}
ZERO_COST: dict[str, Any] = {**PUT, "strategy": "zero_cost_collar", "roll_every": 12}


def _model(tmp_path: Path) -> LabViewModel:
    folder = tmp_path / "ws"
    WorkspaceViewModel().create(folder)
    workspace = WorkspaceViewModel()
    workspace.open(folder)
    return LabViewModel(workspace, examples_source=lambda: ROOT)


def _content(model: LabViewModel) -> dict[str, Any]:
    return tomllib.loads(model.text)


# ----------------------------------------------------------------------- the view-model
def test_sleeves_in_the_view_model(tmp_path: Path) -> None:
    model = _model(tmp_path)
    model.create("mine")
    model.set_blocks(["developed_equity", "euro_gov_10y", "euro_cash"])
    assert model.sleeves() == {}
    model.set_sleeve("equity_put90", PUT)
    content = _content(model)
    assert content["project"]["format"] == 3  # [protection] needs format 3
    assert list(content) == ["project", "portfolio", "protection", "candidates", "analyses"]
    assert model.sleeves() == {"equity_put90": PUT}
    model.add_candidate("protected")
    model.set_weight("protected", "equity_put90", "60")
    model.set_weight("protected", "euro_gov_10y", "40")
    assert model.weight_rows() == ["developed_equity", "euro_gov_10y", "euro_cash", "equity_put90"]
    assert model.totals()["protected"] == (1.0, "")  # the library's sum, sleeves counted
    # A block dropped: its weights go, the sleeve's stay.
    model.set_blocks(["developed_equity", "euro_cash"])
    assert _content(model)["candidates"]["protected"] == {"equity_put90": 0.6}
    # Renamed: the candidates' weights follow.
    model.set_sleeve("put90", PUT, old="equity_put90")
    assert _content(model)["candidates"]["protected"] == {"put90": 0.6}
    assert list(model.sleeves()) == ["put90"]
    with pytest.raises(AppError) as error:
        model.set_sleeve("put90", PUT)
    assert error.value.text("en") == "put90 already exists."
    with pytest.raises(AppError) as error:
        model.set_sleeve("bad/name", PUT)
    assert error.value.key == "error.bad_name"
    model.set_sleeve("b", COLLAR)
    model.set_sleeve("c", ZERO_COST)
    assert len(model.sleeves()) == MAX_SLEEVES == 3
    with pytest.raises(AppError) as error:
        model.set_sleeve("d", PUT)
    assert error.value.text("en") == "At most 3 protected sleeves."
    model.set_sleeve("c", PUT, old="c")  # editing one of three is fine
    assert model.sleeves()["c"] == PUT
    # Removed: its weights go with it, and the table when it is empty.
    model.remove_sleeve("put90")
    assert _content(model)["candidates"]["protected"] == {}
    assert list(model.sleeves()) == ["b", "c"]
    model.remove_sleeve("b")
    model.remove_sleeve("c")
    assert "protection" not in _content(model)
    assert _content(model)["project"]["format"] == 3  # the format stays


def test_the_short_forms_carry_the_sleeves(tmp_path: Path) -> None:
    model = _model(tmp_path)
    model.import_project(PROTECTED)
    text = model.text.replace(
        "balanced = { developed_equity = 0.6, euro_gov_10y = 0.4 }\n"
        "balanced_protected = { equity_put90 = 0.6, euro_gov_10y = 0.4 }",
        "balanced_protected = { equity_put90 = 0.6, euro_gov_10y = 0.4 }\n"
        "balanced = { developed_equity = 0.6, euro_gov_10y = 0.4 }",
    )  # the protected candidate first: the history form shows it
    model.set_text(text)
    history = model.analysis_form("history").to_config()["parameters"]
    assert isinstance(history, Mapping)
    assert history["blocks"] == ["developed_equity", "euro_gov_10y"]
    assert history["weights"] == {"equity_put90": 0.6, "euro_gov_10y": 0.4}
    assert history["protection"]["equity_put90"]["volatility"] == {
        "rule": "realised", "window": 36, "ratio": 1.2,
    }  # fmt: skip
    model.apply_form("history", model.analysis_form("history"))
    assert "protection" not in _content(model)["analyses"]["history"]  # the project's own
    future = model.analysis_form("future").to_config()["parameters"]
    assert isinstance(future, Mapping)
    assert future["protection"]["equity_put90"]["volatility"] == {"rule": "assumed", "ratio": 1.2}
    model.set_analysis("check", True)
    check = model.analysis_form("check").to_config()["parameters"]
    assert isinstance(check, Mapping)
    assert check["weights"] == {"developed_equity": 0.6, "euro_gov_10y": 0.4}  # no sleeve
    assert "protection" not in check
    model.set_analysis("shocks", True)
    shocks = model.analysis_form("shocks").to_config()["parameters"]
    assert isinstance(shocks, Mapping)
    assert list(shocks["candidates"]) == ["balanced"]


# ------------------------------------------------------------------------- the dialog
@pytest.mark.parametrize("table", [PUT, COLLAR, ZERO_COST])
def test_the_dialog_gives_back_what_it_was_given(qapp: QApplication, table: dict[str, Any]) -> None:
    blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]
    dialog = SleeveDialog("en", blocks, "a_sleeve", table)
    assert dialog.result_table() == ("a_sleeve", table)
    assert dialog.call_strike.isEnabled() == (table["strategy"] == "collar")
    scaled = table["volatility"]["rule"] == "scaled"
    assert (dialog.ratio.isEnabled(), dialog.value.isEnabled()) == (scaled, not scaled)
    assert dialog.rate_value.isEnabled() == (table["rate"]["source"] == "fixed")


def test_a_new_sleeve_in_the_dialog(qapp: QApplication) -> None:
    dialog = SleeveDialog("it", ["developed_equity", "euro_cash"])
    assert dialog.windowTitle() == "Sleeve protetta"
    dialog.name.setText(" equity_put90 ")
    assert dialog.result_table() == ("equity_put90", PUT)  # the defaults: the note's sleeve
    dialog.strategy.setCurrentIndex(dialog.strategy.findData("collar"))
    dialog.call_strike.setValue(110)
    dialog.rule.setCurrentIndex(dialog.rule.findData("constant"))
    dialog.value.setValue(18)
    dialog.rate.setCurrentIndex(dialog.rate.findData("fixed"))
    dialog.rate_value.setValue(2)
    dialog.roll_every.setCurrentIndex(dialog.roll_every.findData(6))
    _, table = dialog.result_table()
    assert table["call_strike"] == 1.1
    assert table["volatility"] == {"rule": "constant", "value": 0.18}
    assert table["rate"] == {"source": "fixed", "value": 0.02}
    assert table["roll_every"] == 6
    odd = SleeveDialog("en", ["developed_equity"], "x", {**PUT, "roll_every": 2,
                                                          "block": "us_equity"})  # fmt: skip
    assert odd.result_table()[1]["roll_every"] == 2  # a value the list lacks is kept
    assert odd.result_table()[1]["block"] == "us_equity"  # the library will say what is wrong


# ------------------------------------------------------------------------- the screen
def _window(folder: Path) -> tuple[MainWindow, User]:
    user = User(folder)
    settings = nerd(SettingsViewModel(Memory(), system_language="en_GB"))
    window = MainWindow(kinds=KINDS, dialogs=user.dialogs(), settings=settings,
                        now=lambda: NOW, starter=Held())  # fmt: skip
    window.home.open_button.click()
    window.go_to(window.lab)
    return window, user


def _examples(tmp_path: Path) -> Path:
    return HomeViewModel(
        WorkspaceViewModel(),
        now=lambda: NOW,
        examples_source=lambda: ROOT,
    ).make_examples(tmp_path, "ws")


def _texts(widget: Any) -> list[str]:
    return [label.text() for label in widget.findChildren(QLabel)]


def test_the_protection_box_and_the_weights(qapp: QApplication, tmp_path: Path) -> None:
    window, user = _window(_examples(tmp_path))
    lab = window.lab
    lab.refresh()
    assert lab.show_project("example-protection")
    name = {f.id: f.name("en") for f in block_facts()}["developed_equity"]
    row = [lab.sleeves.item(0, c).text() for c in range(lab.sleeves.columnCount())]  # type: ignore[union-attr]
    assert row == ["equity_put90", name, "Put", "put 90 %", "every 3 months",
                   "1.2 times the block's, 36 months"]  # fmt: skip
    assert lab.weights.rowCount() == 5  # three blocks, the sleeve, the total
    assert row_headers(lab.weights)[3] == f"equity_put90 (protected {name})"
    cell = lab.weights.item(3, 1)
    assert cell is not None
    assert cell.text() == "60"
    cell.setText("50")
    assert _content(lab.model)["candidates"]["balanced_protected"]["equity_put90"] == 0.5
    qapp.processEvents()  # the table is redrawn after the cell's own signal
    total = lab.weights.item(4, 1)
    assert total is not None
    assert total.text() == "90 %"
    # Add, edit and remove through the dialog (answered here).
    answers: list[tuple[str, dict[str, Any]] | None] = [None, ("bonds", COLLAR)]
    asked: list[tuple[list[str], str | None]] = []

    def ask(blocks: list[str], name: str | None, table: Mapping[str, Any] | None) -> Any:
        asked.append((blocks, name))
        return answers.pop(0)

    lab.ask_sleeve = ask
    lab.add_sleeve_button.click()  # cancelled: nothing
    assert lab.sleeves.rowCount() == 1
    lab.add_sleeve_button.click()
    assert lab.sleeves.rowCount() == 2
    assert asked[0] == (["developed_equity", "euro_gov_10y", "euro_cash"], None)
    assert lab.sleeves.item(1, 3).text() == "put 95 %, call 110 %"  # type: ignore[union-attr]
    assert lab.sleeves.item(1, 5).text() == "18 %"  # type: ignore[union-attr]
    user.choice = "bonds"
    answers.append(("bonds2", {**COLLAR, "put_strike": 0.9}))
    lab.edit_sleeve_button.click()
    assert asked[-1][1] == "bonds"
    assert list(lab.model.sleeves()) == ["equity_put90", "bonds2"]
    user.choice = None
    lab.edit_sleeve_button.click()  # no sleeve chosen: nothing asked
    lab.remove_sleeve_button.click()
    assert len(asked) == 3
    answers.append(("third", PUT))
    lab.add_sleeve_button.click()
    assert not lab.add_sleeve_button.isEnabled()  # three: no fourth
    answers.append(("equity_put90", PUT))
    lab._add_sleeve()  # a name taken: the message says so
    assert lab.message.text() == "equity_put90 already exists."
    user.choice = "third"
    lab.remove_sleeve_button.click()
    user.choice = "bonds2"
    lab.remove_sleeve_button.click()
    assert list(lab.model.sleeves()) == ["equity_put90"]
    assert lab.add_sleeve_button.isEnabled()
    window.close()


def test_the_comparison_with_a_sleeve(qapp: QApplication, tmp_path: Path) -> None:
    window, _ = _window(_examples(tmp_path))
    lab = window.lab
    lab.refresh()
    lab.show_project("example-protection")
    lab.ticks["shocks"].click()  # an analysis without sleeves
    lab.check_button.click()
    assert lab.message.text() == "The project is valid: 4 analyses to run."
    for config in lab.model.run_all():
        assert run_experiment(config, kinds=KINDS, overwrite=True).succeeded
    lab._show_comparison()
    texts = _texts(lab)
    assert (
        "The candidates' histories cover different periods (Balanced from 2014-12-31, "
        "Balanced protected from 2017-12-31): set start in the history analysis to compare them "
        "over the same months."
    ) in texts
    assert ("Not applicable: holds a protected sleeve, which this analysis does not model."
            in texts)  # fmt: skip
    assert "Without protection: deepest fall" in texts
    assert "Chance of a fall beyond 30%" in texts
    window.close()


def test_odd_tables_are_shown_as_written(qapp: QApplication, tmp_path: Path) -> None:
    """The screen shows what the file says; *Check* says what is wrong with it."""
    window, user = _window(_examples(tmp_path))
    lab = window.lab
    lab.refresh()
    lab.show_project("example-protection")
    text = lab.model.text.replace('strategy = "put"', 'strategy = "straddle"')
    scaled = 'volatility = { rule = "scaled", ratio = 1.2, window = 36 }'
    for volatility, shown in (
        ('volatility = { rule = "scaled", ratio = "high", window = 36 }',
         "high times the block's, 36 months"),
        ('volatility = { rule = "smile" }', "smile"),
        ("volatility = 3", "3"),
    ):  # fmt: skip
        lab.model.set_text(text.replace(scaled, volatility))
        lab._render()
        cells = [lab.sleeves.item(0, c).text() for c in (2, 5)]  # type: ignore[union-attr]
        assert cells == ["straddle", shown]
    # An edit cancelled in the dialog changes nothing.
    lab.model.set_text(text)
    lab._render()
    user.choice = "equity_put90"
    lab.ask_sleeve = lambda blocks, name, table: None
    lab.edit_sleeve_button.click()
    assert lab.model.text == text
    window.close()


def test_a_protection_that_is_not_a_table_and_an_odd_format(tmp_path: Path) -> None:
    model = _model(tmp_path)
    model.create("mine")
    content = _content(model)
    model.set_text(tomli_w.dumps({"protection": 3, **content}))
    assert model.sleeves() == {}
    content["project"]["format"] = "three"
    model.set_text(tomli_w.dumps(content))
    model.set_sleeve("put", PUT)
    assert _content(model)["project"]["format"] == "three"  # left for the library to refuse
