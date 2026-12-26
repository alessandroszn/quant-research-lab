"""The Portfolios screen's forms (design note 14.6b, step R6)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QComboBox, QDateEdit, QDialog, QLineEdit

from qrlab.experiments.holdings_files import read_holdings_choices, write_holdings_choices
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.portfolios import INSTRUMENT_FIELDS, NATIVE_COLUMNS
from qrlab_app.block_picker import BlockDialog
from qrlab_app.portfolio import PortfolioViewModel, Problem
from qrlab_app.portfolio_dialogs import InstrumentDialog, TransactionDialog
from qrlab_app.portfolio_screen import PortfolioScreen
from qrlab_app.viewmodels import WorkspaceViewModel
from qrlab_app.widgets import Dialogs
from support.issuer_files import vanguard_file
from table_helpers import column_headers

TODAY = date(2026, 11, 19)


def _row(**cells: str) -> dict[str, str]:
    return dict.fromkeys(NATIVE_COLUMNS, "") | cells


def test_a_transaction_form_in_italian(qapp: QApplication) -> None:
    cells = _row(kind="dividend", trade_date="not a date", isin="XS0000000009", amount="12.5",
                 amount_currency="USD", fees="0", fees_currency="EUR", taxes="3.3",
                 taxes_currency="EUR")  # fmt: skip
    dialog = TransactionDialog("dividend", cells, [("IE0000000012", "World")], "it", TODAY)
    assert dialog.windowTitle() == "Dividendo"
    day = dialog.fields["trade_date"]
    assert isinstance(day, QDateEdit)
    assert day.date().toString("yyyy-MM-dd") == "2026-11-19"  # no date yet: today
    fund = dialog.fields["isin"]
    assert isinstance(fund, QComboBox)
    assert [fund.itemData(i) for i in range(fund.count())] == ["IE0000000012", "XS0000000009"]
    assert fund.currentData() == "XS0000000009"  # a fund no longer listed keeps its ISIN
    amount = dialog.fields["amount"]
    assert isinstance(amount, QLineEdit)
    assert amount.text() == "12,5"  # the Italian decimal mark on screen
    assert dialog.currencies["amount_currency"].currentText() == "USD"
    amount.setText("13,75")
    dialog.currencies["taxes_currency"].setCurrentText("eur ")
    dialog.fields["taxes"].setText("")  # type: ignore[attr-defined]
    assert dialog.values() == {
        "trade_date": "2026-11-19", "account": "", "isin": "XS0000000009",
        "amount": "13.75", "amount_currency": "USD", "fees": "0", "fees_currency": "EUR",
        "taxes": "", "taxes_currency": "", "note": "",
    }  # fmt: skip


def test_a_fund_form_keeps_unknown_values_visible(qapp: QApplication) -> None:
    known = {"instrument_type": "warrant", "replication": "unknown", "ter": "0.0020"}
    fields = dict.fromkeys(INSTRUMENT_FIELDS, "") | known
    dialog = InstrumentDialog(fields, "en", "A fund")
    kind = dialog.widgets["instrument_type"]
    assert isinstance(kind, QComboBox)
    assert kind.currentText() == "warrant"  # not a library value: shown, refused on save
    assert dialog.widgets["replication"].currentText() == "Not known"  # type: ignore[union-attr]
    asset_class = dialog.widgets["asset_class"]
    assert isinstance(asset_class, QComboBox)
    assert asset_class.currentIndex() == -1  # nothing chosen yet
    assert dialog.values() == {}  # nothing changed
    kind.setCurrentIndex(kind.findData("etf"))
    assert dialog.values() == {"instrument_type": "etf"}


class Refuse:
    """Every form cancelled."""

    def __init__(self) -> None:
        self.opened = 0

    def __call__(self, dialog: QDialog) -> bool:
        self.opened += 1
        return False


def test_cancel_changes_nothing(qapp: QApplication, tmp_path: Path) -> None:
    workspace = WorkspaceViewModel()
    workspace.create(tmp_path / "ws")
    model = PortfolioViewModel(
        workspace, kinds=KINDS, now=lambda: datetime(2026, 11, 19, tzinfo=UTC)
    )
    dialogs = Dialogs(
        pick_folder=lambda t: None, ask_text=lambda p: "mine", ask_choice=lambda p, o: None,
        confirm=lambda q: True, ask_save=lambda q: "discard", inform=lambda m: None,
        open_path=lambda p: None, pick_file=lambda t: None, pick_save_file=lambda t, n: None,
    )  # fmt: skip
    screen = PortfolioScreen(model, dialogs, "en", on_report=lambda _path, _kind: None)
    screen.new_button.click()
    model.add_instrument()
    model.add_transaction("deposit")
    screen._render()
    refuse = Refuse()
    screen.open_dialog = refuse
    before = ([dict(r) for r in model.transactions], [dict(i) for i in model.instruments])
    screen.add_instrument_button.click()
    screen.transactions.doubleClicked.emit(screen.transactions.model().index(0, 0))
    screen.instruments.doubleClicked.emit(screen.instruments.model().index(0, 0))
    assert refuse.opened == 3
    assert (model.transactions, model.instruments) == before


def test_a_typed_block_redraws_after_its_own_signal(qapp: QApplication, tmp_path: Path) -> None:
    """Fix 2026-12: the blocks table is not cleared inside the edited cell's own signal."""
    workspace = WorkspaceViewModel()
    workspace.create(tmp_path / "ws")
    model = PortfolioViewModel(
        workspace, kinds=KINDS, now=lambda: datetime(2026, 11, 19, tzinfo=UTC)
    )
    dialogs = Dialogs(
        pick_folder=lambda t: None, ask_text=lambda p: "mine", ask_choice=lambda p, o: None,
        confirm=lambda q: True, ask_save=lambda q: "discard", inform=lambda m: None,
        open_path=lambda p: None, pick_file=lambda t: None, pick_save_file=lambda t, n: None,
    )  # fmt: skip
    screen = PortfolioScreen(model, dialogs, "en", on_report=lambda _path, _kind: None)
    screen.new_button.click()
    row = model.add_instrument()
    model.update_instrument(row, {"isin": "IE0000000012", "asset_class": "equity",
                                  "benchmark": "MSCI World", "currency": "USD"})  # fmt: skip
    screen.add_block_button.click()
    cell, suggestion = screen.blocks.item(0, 0), screen.blocks.item(0, 3)
    assert cell is not None
    assert suggestion is not None
    cell.setText("IE0000000012")
    assert shiboken6.isValid(cell)  # the cell outlives its own signal
    assert model.blocks[0]["holding"] == "IE0000000012"  # the edit is in the model
    assert suggestion.text() == ""  # not redrawn yet
    qapp.processEvents()
    assert not shiboken6.isValid(cell)  # redrawn from the model: new items
    redrawn = screen.blocks.item(0, 3)
    assert redrawn is not None
    assert redrawn.text() == "developed_equity"


def test_the_benchmark_tab(qapp: QApplication, tmp_path: Path) -> None:
    """Design note 20.3, D: blocks chosen in the picker, weights typed, the total beside them."""
    workspace = WorkspaceViewModel()
    workspace.create(tmp_path / "ws")
    model = PortfolioViewModel(
        workspace, kinds=KINDS, now=lambda: datetime(2026, 11, 19, tzinfo=UTC)
    )
    dialogs = Dialogs(
        pick_folder=lambda t: None, ask_text=lambda p: "mine", ask_choice=lambda p, o: None,
        confirm=lambda q: True, ask_save=lambda q: "discard", inform=lambda m: None,
        open_path=lambda p: None, pick_file=lambda t: None, pick_save_file=lambda t, n: None,
    )  # fmt: skip
    screen = PortfolioScreen(model, dialogs, "it", on_report=lambda _path, _kind: None)
    tab = screen.benchmark_page
    assert not tab.isEnabled()  # no portfolio yet
    screen.new_button.click()
    assert tab.isEnabled()
    screen.tabs.setCurrentWidget(tab)
    assert "Nessun benchmark" in tab.total.text()

    def tick(dialog: QDialog) -> bool:
        assert isinstance(dialog, BlockDialog)
        dialog.picker.choose(["developed_equity", "euro_cash"])
        return True

    screen.open_dialog = tick
    tab.choose_button.click()
    assert tab.name.text() == model.benchmark.name == "Il mio benchmark"
    assert tab.weights.rowCount() == 2
    assert "?" in tab.total.text()
    for row, text in enumerate(("62,5", "30")):
        tab.weights.item(row, 1).setText(text)  # type: ignore[union-attr]
    assert model.benchmark.weights == {"developed_equity": "62.5", "euro_cash": "30"}
    assert tab.total.text() == "Totale: 92,5 %, non 100 %"
    tab.weights.item(1, 1).setText("37,5")  # type: ignore[union-attr]
    assert tab.total.text() == "Totale: 100 %"
    tab.rebalancing.setCurrentIndex(tab.rebalancing.findData("never"))
    tab.rebalancing.activated.emit(tab.rebalancing.currentIndex())
    assert model.benchmark.rebalancing == "never"
    tab.name.setText("")
    tab.name.textEdited.emit("Prova")
    assert model.benchmark.name == "Prova"
    screen._render()
    assert tab.weights.item(0, 1).text() == "62,5"  # type: ignore[union-attr]

    refuse = Refuse()
    screen.open_dialog = refuse
    tab.choose_button.click()
    assert refuse.opened == 1
    assert len(model.benchmark.weights) == 2
    tab.weights.setCurrentCell(0, 0)
    screen.remove_button.click()
    assert list(model.benchmark.weights) == ["euro_cash"]
    tab.weights.setCurrentCell(-1, -1)
    screen.remove_button.click()  # nothing chosen: nothing removed
    assert len(model.benchmark.weights) == 1
    screen.tabs.setCurrentWidget(screen.instruments)
    screen._show_problem(Problem("benchmark", None, "portfolio.library", {"error": "0.375"}))
    assert screen.tabs.currentWidget() is tab
    assert "0.375" in screen.message.text()


def test_the_tab_of_what_the_funds_hold(qapp: QApplication, tmp_path: Path) -> None:
    """Design note 20.6, E: choose a file, see what it says, remove it."""
    workspace = WorkspaceViewModel()
    workspace.create(tmp_path / "ws")
    model = PortfolioViewModel(
        workspace, kinds=KINDS, now=lambda: datetime(2026, 11, 19, tzinfo=UTC)
    )
    asked: list[str] = []
    answers: list[Path | None] = []

    def pick(title: str) -> Path | None:
        asked.append(title)
        return answers.pop(0)

    dialogs = Dialogs(
        pick_folder=lambda t: None, ask_text=lambda p: "mine", ask_choice=lambda p, o: None,
        confirm=lambda q: True, ask_save=lambda q: "discard", inform=lambda m: None,
        open_path=lambda p: None, pick_file=pick, pick_save_file=lambda t, n: None,
    )  # fmt: skip
    screen = PortfolioScreen(model, dialogs, "it", on_report=lambda _path, _kind: None)
    tab = screen.holdings_page
    assert not tab.isEnabled()  # no portfolio yet
    screen.new_button.click()
    assert tab.isEnabled()
    screen.tabs.setCurrentWidget(tab)
    assert "Aggiungi prima un fondo" in tab.details.text()
    assert not tab.choose_button.isEnabled()
    tab.choose()
    assert "Scegli prima un fondo" in screen.message.text()
    screen.remove_button.click()  # nothing to remove
    for isin, name, replication in (
        ("IE0000000012", "Mondo", "physical_full"), ("IE0000000020", "Swap", "synthetic"),
    ):  # fmt: skip
        model.add_instrument_with({"isin": isin, "name": name, "instrument_type": "etf",
                                   "replication": replication})  # fmt: skip
    screen._render()

    def cells(row: int) -> list[str]:
        return [tab.funds.item(row, c).text() for c in range(tab.funds.columnCount())]  # type: ignore[union-attr]

    assert cells(0) == ["Mondo", "nessun file", "", "", ""]
    good = tmp_path / "Holdings details.xlsx"
    good.write_bytes(vanguard_file())
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n", encoding="utf-8")
    answers += [None, bad, good]
    tab.choose_button.click()  # cancelled
    tab.choose_button.click()
    assert "non è un file di titoli che so leggere" in screen.message.text()
    assert cells(0)[1] == "nessun file"
    tab.choose_button.click()
    assert cells(0) == ["Mondo", "Vanguard (Europe)", "31/10/2026", "2", "99,50 %"]
    assert "Alpha Corp (70,00 %), Beta KK (29,50 %)" in tab.details.text()
    assert "File riconosciuto" in screen.message.text()

    tab.funds.setCurrentCell(1, 0)
    assert "con gli swap" in tab.details.text()
    answers.append(good)
    tab.funds.doubleClicked.emit(tab.funds.model().index(1, 0))
    assert "indice di Swap" in asked[-1]
    assert "il report usa i titoli dell'indice" in tab.details.text()
    current = tab.current()
    assert current is not None
    assert current.isin == "IE0000000020"  # the row stays chosen
    assert model.holdings["IE0000000020"].describes.value == "index"
    screen.remove_button.click()
    assert cells(1)[1] == "nessun file"
    assert screen.message.text() == ""  # never saved: nothing stays on the disk

    screen.tabs.setCurrentWidget(screen.instruments)
    screen._show_problem(
        Problem("holdings", None, "holdings.problem_missing", {"isin": "IE0000000012"})
    )
    assert screen.tabs.currentWidget() is tab
    current = tab.current()
    assert current is not None
    assert current.isin == "IE0000000012"
    assert "non è più nella cartella" in screen.message.text()

    folder = tmp_path / "ws" / "portfolios" / "mine"
    write_holdings_choices(folder, model.holdings)  # as a saved file: it stays when removed
    model.holdings = read_holdings_choices(folder)
    model.remove_instrument(0)
    screen._render()
    tab.funds.setCurrentCell(1, 0)
    assert "non è tra i fondi" in tab.details.text()
    assert not tab.choose_button.isEnabled()
    asked.clear()
    tab.choose()
    assert asked == []
    screen.remove_button.click()
    assert "Resta in" in screen.message.text()
    assert tab.funds.rowCount() == 1


def test_the_blocks_table_on_the_screen(qapp: QApplication, tmp_path: Path) -> None:
    """Design note 15.2b: typed in place, the suggestion read-only beside it."""
    workspace = WorkspaceViewModel()
    workspace.create(tmp_path / "ws")
    model = PortfolioViewModel(
        workspace, kinds=KINDS, now=lambda: datetime(2026, 11, 19, tzinfo=UTC)
    )
    dialogs = Dialogs(
        pick_folder=lambda t: None, ask_text=lambda p: "mine", ask_choice=lambda p, o: None,
        confirm=lambda q: True, ask_save=lambda q: "discard", inform=lambda m: None,
        open_path=lambda p: None, pick_file=lambda t: None, pick_save_file=lambda t, n: None,
    )  # fmt: skip
    screen = PortfolioScreen(model, dialogs, "en", on_report=lambda _path, _kind: None)
    screen.new_button.click()
    row = model.add_instrument()
    model.update_instrument(row, {"isin": "IE0000000012", "asset_class": "equity",
                                  "benchmark": "MSCI World", "currency": "USD"})  # fmt: skip
    screen.add_block_button.click()
    assert screen.tabs.currentWidget() is screen.blocks_page
    assert screen.blocks.rowCount() == 1
    assert column_headers(screen.blocks) == [
        "Holding (ISIN or currency)", "Building block", "Share (0.9 is 90 %)", "Suggestion",
    ]  # fmt: skip
    screen.blocks.item(0, 0).setText("IE0000000012")  # type: ignore[union-attr]
    screen.blocks.item(0, 1).setText("developed_equity")  # type: ignore[union-attr]
    screen.blocks.item(0, 2).setText("0.9")  # type: ignore[union-attr]
    qapp.processEvents()  # the table is redrawn after the cell's own signal
    assert model.blocks == [
        {"holding": "IE0000000012", "block": "developed_equity", "share": "0.9"}
    ]
    suggestion = screen.blocks.item(0, 3)
    assert suggestion is not None
    assert suggestion.text() == "developed_equity"
    assert suggestion.toolTip() == "the benchmark is of developed markets"
    assert not suggestion.flags() & Qt.ItemFlag.ItemIsEditable
    suggestion.setText("ignored")  # not a column of the model
    assert len(model.blocks[0]) == 3
    screen.tabs.setCurrentWidget(screen.instruments)
    model.add_block_row()
    screen._render()
    screen.tabs.setCurrentWidget(screen.blocks_page)
    screen.blocks.setCurrentCell(1, 0)
    screen.remove_button.click()
    assert len(model.blocks) == 1
    screen.blocks.setCurrentCell(-1, -1)
    screen.remove_button.click()  # nothing chosen: nothing removed
    assert len(model.blocks) == 1
    screen.tabs.setCurrentWidget(screen.instruments)
    screen._show_problem(Problem("blocks", None, "portfolio.library", {"error": "add up to 0.9"}))
    assert "add up to 0.9" in screen.message.text()
    assert screen.tabs.currentWidget() is screen.blocks_page
