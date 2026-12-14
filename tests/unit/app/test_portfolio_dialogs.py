"""The Portfolios screen's forms (design note 14.6b, step R6)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QComboBox, QDateEdit, QDialog, QLineEdit

from qrlab.experiments.kinds import KINDS
from qrlab.experiments.portfolios import INSTRUMENT_FIELDS, NATIVE_COLUMNS
from qrlab_app.portfolio import PortfolioViewModel, Problem
from qrlab_app.portfolio_dialogs import InstrumentDialog, TransactionDialog
from qrlab_app.portfolio_screen import PortfolioScreen
from qrlab_app.viewmodels import WorkspaceViewModel
from qrlab_app.widgets import Dialogs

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
    screen = PortfolioScreen(model, dialogs, "en", on_report=lambda path: None)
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
    screen = PortfolioScreen(model, dialogs, "en", on_report=lambda path: None)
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
    screen = PortfolioScreen(model, dialogs, "en", on_report=lambda path: None)
    screen.new_button.click()
    row = model.add_instrument()
    model.update_instrument(row, {"isin": "IE0000000012", "asset_class": "equity",
                                  "benchmark": "MSCI World", "currency": "USD"})  # fmt: skip
    screen.add_block_button.click()
    assert screen.tabs.currentWidget() is screen.blocks_page
    assert screen.blocks.rowCount() == 1
    assert [screen.blocks.horizontalHeaderItem(c).text() for c in range(4)] == [  # type: ignore[union-attr]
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
