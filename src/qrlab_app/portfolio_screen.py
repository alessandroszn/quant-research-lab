"""The Portfolio screen (phase 8.8b): describe a portfolio, then build a report.

The transactions and the funds are read-only lists in the user's language; a row is added or
changed in a form that shows only its fields (design note 14.6b, step R6). The widgets only
show :class:`qrlab_app.portfolio.PortfolioViewModel` and forward edits to it; every check and
every file is the library's. The building blocks (15.2b) are a table edited in place, with the
library's suggestion beside each fund, never applied. The benchmark (20.3) has its own tab,
:class:`qrlab_app.benchmark_tab.BenchmarkTab`, and so do the funds' holdings files (20.6),
:class:`qrlab_app.holdings_tab.HoldingsTab`, and their prices (22.20),
:class:`qrlab_app.prices_tab.PricesTab`.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from qrlab_app.benchmark_tab import BenchmarkTab
from qrlab_app.controls import Flow
from qrlab_app.holdings_tab import HoldingsTab
from qrlab_app.portfolio import PortfolioViewModel, Problem
from qrlab_app.portfolio_dialogs import InstrumentDialog, TransactionDialog
from qrlab_app.portfolio_forms import (
    INSTRUMENT_SUMMARY,
    KIND_NAMES,
    TRANSACTION_SUMMARY,
    instrument_cells,
    kind_from_name,
    kind_name,
    transaction_cells,
)
from qrlab_app.prices_tab import PricesTab
from qrlab_app.strings import tr
from qrlab_app.viewmodels import AppError
from qrlab_app.widgets import Dialogs, FirstStep

__all__ = ["BLOCK_HEADERS", "PortfolioScreen", "run_dialog"]

BLOCK_HEADERS = (
    ("Holding (ISIN or currency)", "Posizione (ISIN o valuta)"),
    ("Building block", "Mattone"),
    ("Share (0.9 is 90 %)", "Quota (0,9 è il 90 %)"),
    ("Suggestion", "Suggerimento"),
)
"""The blocks table's columns: holding, block, share (edited) and the suggestion (read-only)."""
_BLOCK_COLUMNS = ("holding", "block", "share")


def run_dialog(dialog: QDialog) -> bool:  # pragma: no cover - waits for the user
    """Show a form and wait; ``True`` when the user pressed OK."""
    return dialog.exec() == QDialog.DialogCode.Accepted


class PortfolioScreen(QWidget):
    """Portfolios of the workspace; transactions and instruments of the selected one."""

    def __init__(
        self,
        model: PortfolioViewModel,
        dialogs: Dialogs,
        language: str,
        *,
        on_report: Callable[[Path, str], None],
        currency: Callable[[], str] = lambda: "EUR",
    ) -> None:
        """Build the screen.

        ``on_report`` opens a config it created, given its kind; ``currency`` is the one new
        analyses start from.
        """
        super().__init__()
        self.model = model
        self.dialogs = dialogs
        self.language = language
        self.on_report = on_report
        self.currency = currency
        self.portfolios = QListWidget()
        self.portfolios.itemClicked.connect(self._selected)
        self.new_button = QPushButton(tr("portfolio.new", language))
        self.new_button.clicked.connect(self._new)
        self.refresh_button = QPushButton(tr("screen.refresh", language))
        self.refresh_button.clicked.connect(self.refresh)
        # Forms are opened through this, so that tests can fill them in (design 14.6b, R6).
        self.open_dialog: Callable[[QDialog], bool] = run_dialog
        self.transactions = QTableWidget()
        self.instruments = QTableWidget()
        for table, edit in ((self.transactions, self._edit_transaction),
                            (self.instruments, self._edit_instrument)):  # fmt: skip
            table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            table.verticalHeader().setVisible(False)
            table.doubleClicked.connect(lambda index, edit=edit: edit(index.row()))
        self.hint = QLabel(tr("portfolio.edit_hint", language))
        self.hint.setProperty("role", "caption")
        self.blocks = QTableWidget()  # edited in place: three short cells per row
        self.blocks.verticalHeader().setVisible(False)
        self.blocks.itemChanged.connect(self._block_changed)
        self._drawing = False
        self._redraw_pending = False  # a redraw waits for the next turn of the loop
        self.blocks_hint = QLabel(tr("portfolio.blocks_hint", language))
        self.blocks_hint.setWordWrap(True)
        self.blocks_hint.setProperty("role", "caption")
        blocks_page = QWidget()
        blocks_layout = QVBoxLayout(blocks_page)
        blocks_layout.addWidget(self.blocks_hint)
        blocks_layout.addWidget(self.blocks, 1)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.transactions, tr("portfolio.transactions", language))
        self.tabs.addTab(self.instruments, tr("portfolio.instruments", language))
        self.prices_page = PricesTab(
            model, dialogs, language, on_message=lambda text: self.message.setText(text)
        )
        self.tabs.addTab(self.prices_page, tr("portfolio.prices", language))
        self.tabs.addTab(blocks_page, tr("portfolio.blocks", language))
        self.blocks_page = blocks_page
        self.benchmark_page = BenchmarkTab(
            model, language, open_dialog=lambda dialog: self.open_dialog(dialog)
        )
        self.tabs.addTab(self.benchmark_page, tr("portfolio.benchmark", language))
        self.holdings_page = HoldingsTab(
            model, dialogs, language, on_message=lambda text: self.message.setText(text)
        )
        self.tabs.addTab(self.holdings_page, tr("portfolio.holdings", language))
        self.add_button = QPushButton(tr("portfolio.add_row", language))
        self.add_instrument_button = QPushButton(tr("portfolio.add_instrument", language))
        self.add_block_button = QPushButton(tr("portfolio.add_block", language))
        self.add_block_button.clicked.connect(self._add_block)
        self.remove_button = QPushButton(tr("portfolio.remove", language))
        self.start_button = QPushButton(tr("portfolio.start", language))
        self.save_button = QPushButton(tr("portfolio.save", language))
        self.save_button.setProperty("role", "primary")
        self.report_button = QPushButton(tr("portfolio.create_report", language))
        self.explain_button = QPushButton(tr("portfolio.explain", language))
        self.explain_button.setToolTip(tr("portfolio.explain.tip", language))
        self.explain_button.clicked.connect(self._explain)
        self.add_button.clicked.connect(self._add_transaction)
        self.add_instrument_button.clicked.connect(self._add_instrument)
        self.remove_button.clicked.connect(self._remove)
        self.start_button.clicked.connect(self._start)
        self.save_button.clicked.connect(self._save)
        self.report_button.clicked.connect(self._report)
        self.message = QLabel("")
        self.message.setWordWrap(True)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(QLabel(tr("portfolio.list", language)))
        left_layout.addWidget(self.portfolios)
        left_layout.addWidget(self.new_button)
        left_layout.addWidget(self.refresh_button)
        centre = QWidget()
        centre_layout = QVBoxLayout(centre)
        centre_layout.addWidget(self.tabs, 1)
        centre_layout.addWidget(self.hint)
        edit_row = Flow()  # on two rows when the window is small or the text large
        for button in (
            self.add_button,
            self.add_instrument_button,
            self.add_block_button,
            self.remove_button,
            self.start_button,
        ):
            edit_row.addWidget(button)
        file_row = QHBoxLayout()
        file_row.addWidget(self.save_button)
        file_row.addWidget(self.report_button)
        file_row.addWidget(self.explain_button)
        centre_layout.addLayout(edit_row)
        centre_layout.addLayout(file_row)
        splitter = QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(centre)
        splitter.setSizes([220, 1060])
        self.first_step = FirstStep(
            tr("portfolio.first_title", language),
            tr("portfolio.first_text", language),
            tr("portfolio.new", language),
            self._new,
        )
        self.pages = QStackedWidget()  # without a portfolio, only the first step (22.9)
        self.pages.addWidget(splitter)
        self.pages.addWidget(self.first_step)
        layout = QVBoxLayout(self)
        layout.addWidget(self.pages, 1)
        layout.addWidget(self.message)
        self._render()

    # ------------------------------------------------------------------------ actions
    def refresh(self) -> None:
        """Reload the list of portfolios."""
        try:
            names = self.model.refresh()
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        self.portfolios.clear()
        for name in names:
            item = QListWidgetItem(name)
            self.portfolios.addItem(item)
            if name == self.model.selected:
                self.portfolios.setCurrentItem(item)
        self.pages.setCurrentIndex(0 if names else 1)
        self._enable()

    def reset(self) -> None:
        """Forget the selection and reload (another workspace was opened)."""
        self.model.clear()
        self.message.setText("")
        self._render()
        self.refresh()

    def confirm_discard(self) -> bool:
        """Ask what to do with unsaved edits; ``False`` means stay (cancelled or not valid)."""
        if not self.model.dirty or self.model.selected is None:
            return True
        answer = self.dialogs.ask_save(
            tr("portfolio.unsaved", self.language, name=self.model.selected)
        )
        if answer == "save":
            return self._save()
        if answer == "discard":
            self.model.revert()
            self._render()
            return True
        return False

    def _selected(self, item: QListWidgetItem) -> None:
        name = item.text()
        if name == self.model.selected:
            return
        if not self.confirm_discard():
            self.refresh()
            return
        self._guard(lambda: self.model.select(name))

    def _new(self) -> None:
        if not self.confirm_discard():
            return
        name = self.dialogs.ask_text(tr("portfolio.new_name", self.language))
        if name is not None:
            self._guard(lambda: self.model.create(name))

    def _add_transaction(self) -> None:
        names = [kind_name(kind, self.language) for kind in KIND_NAMES]
        chosen = self.dialogs.ask_choice(tr("portfolio.kind", self.language), names)
        kind = None if chosen is None else kind_from_name(chosen, self.language)
        if kind is None:
            return
        dialog = self._transaction_dialog(kind, self.model.draft_transaction(kind))
        if self.open_dialog(dialog):
            row = self.model.add_transaction_with(kind, dialog.values())
            self._edited("transactions", row)

    def _edit_transaction(self, row: int) -> None:
        cells = self.model.transactions[row]
        dialog = self._transaction_dialog(cells["kind"], cells)
        if self.open_dialog(dialog):
            self.model.update_transaction(row, dialog.values())
            self._edited("transactions", row)

    def _transaction_dialog(self, kind: str, cells: dict[str, str]) -> TransactionDialog:
        funds = [(i["isin"], i["name"]) for i in self.model.instruments]
        today = self.model.now().date()
        return TransactionDialog(kind, cells, funds, self.language, today)

    def _add_instrument(self) -> None:
        title = tr("portfolio.new_fund", self.language)
        dialog = InstrumentDialog(self.model.draft_instrument(), self.language, title)
        if self.open_dialog(dialog):
            row = self.model.add_instrument_with(dialog.values())
            self._edited("instruments", row)

    def _edit_instrument(self, row: int) -> None:
        fields = self.model.instruments[row]
        dialog = InstrumentDialog(fields, self.language, fields["name"] or fields["isin"])
        if self.open_dialog(dialog):
            self.model.update_instrument(row, dialog.values())
            self._edited("instruments", row)

    def _edited(self, table: str, row: int) -> None:
        """Show the row just added or changed; say at once if the library refuses it."""
        self._render()
        widget = self.transactions if table == "transactions" else self.instruments
        self.tabs.setCurrentWidget(widget)
        widget.selectRow(row)
        problem = self.model.row_problem(table, row)
        if problem is None:
            self.message.setText("")
        else:
            self._show_problem(problem)

    def _add_block(self) -> None:
        row = self.model.add_block_row()
        self._render()
        self.tabs.setCurrentWidget(self.blocks_page)
        self.blocks.setCurrentCell(row, 0)

    def _block_changed(self, item: QTableWidgetItem) -> None:
        if self._drawing or item.column() >= len(_BLOCK_COLUMNS):
            return
        self.model.set_block(item.row(), _BLOCK_COLUMNS[item.column()], item.text())
        self._render_later()

    def _render_later(self) -> None:
        """Redraw on the next turn of the event loop, never inside a cell's own signal.

        Redrawing clears the blocks table, which deletes the item still emitting
        ``itemChanged``: Qt would then go on with freed memory (fix 2026-12).
        """
        if not self._redraw_pending:
            self._redraw_pending = True
            QTimer.singleShot(0, self, self._redraw)

    def _redraw(self) -> None:
        self._redraw_pending = False
        self._render()

    def _remove(self) -> None:
        if self.tabs.currentWidget() is self.benchmark_page:
            self.benchmark_page.remove_current()
            return
        if self.tabs.currentWidget() is self.holdings_page:
            self.holdings_page.remove_current()
            return
        if self.tabs.currentWidget() is self.prices_page:
            self.prices_page.remove_current()
            return
        if self.tabs.currentWidget() is self.blocks_page:
            if self.blocks.currentRow() >= 0:
                self.model.remove_block_row(self.blocks.currentRow())
                self._render()
            return
        on_transactions = self.tabs.currentWidget() is self.transactions
        table = self.transactions if on_transactions else self.instruments
        row = table.currentRow()
        if row < 0:
            return
        if on_transactions:
            self.model.remove_transaction(row)
        else:
            self.model.remove_instrument(row)
        self._render()

    def _start(self) -> None:
        day = self.dialogs.ask_text(tr("portfolio.start_date", self.language))
        if day is None:
            return
        if self._guard(lambda: self.model.add_starting_position(day)):
            self.tabs.setCurrentWidget(self.transactions)
            self.message.setText(tr("portfolio.start_added", self.language, day=day.strip()))

    def _save(self) -> bool:
        try:
            problem = self.model.save()
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return False
        if problem is not None:
            self._show_problem(problem)
            return False
        self._render()
        self.message.setText(
            tr(
                "portfolio.saved",
                self.language,
                transactions=len(self.model.transactions),
                instruments=len(self.model.instruments),
            )
        )
        return True

    def _report(self) -> None:
        name = self.dialogs.ask_text(tr("portfolio.report_name", self.language))
        if name is None:
            return
        try:
            path = self.model.create_report(name, self.language, currency=self.currency())
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        self.message.setText(self._created("portfolio.report", path))
        self.on_report(path, "portfolio_report")

    def _explain(self) -> None:
        name = self.dialogs.ask_text(tr("portfolio.explain_name", self.language))
        if name is None:
            return
        try:
            path, asked = self.model.create_explanation(
                name, self.language, currency=self.currency()
            )
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return
        said = self._created("portfolio.explain", path)
        if "difference" not in asked:
            said += " " + tr("portfolio.explain_no_benchmark", self.language)
        elif "attribution" not in asked:
            said += " " + tr("portfolio.explain_no_blocks", self.language)
        self.message.setText(said)
        self.on_report(path, "explain_portfolio")

    def _created(self, key: str, path: Path) -> str:
        """Say what a new config holds, and which funds' prices are not enough yet."""
        end = "_ready" if self.model.prices else "_created"
        said = tr(f"{key}{end}", self.language, name=path.name)
        short = self.model.short_prices() if self.model.prices else []
        if short:
            said += " " + tr("prices.short", self.language, funds=", ".join(short))
        return said

    # ------------------------------------------------------------------------ display
    def _guard(self, action: Callable[[], object]) -> bool:
        try:
            action()
        except AppError as exc:
            self.message.setText(exc.text(self.language))
            return False
        self.message.setText("")
        self._render()
        self.refresh()
        return True

    def _show_problem(self, problem: Problem) -> None:
        table = {"transactions": self.transactions, "blocks": self.blocks}.get(
            problem.table, self.instruments
        )
        pages: dict[str, QWidget] = {
            "blocks": self.blocks_page,
            "benchmark": self.benchmark_page,
            "holdings": self.holdings_page,
            "prices": self.prices_page,
        }
        self.tabs.setCurrentWidget(pages.get(problem.table, table))
        if problem.table == "holdings":
            self.holdings_page.select(str(problem.values["isin"]))
        if problem.table == "prices":
            self.prices_page.select(str(problem.values["isin"]))
        name = tr(f"portfolio.{problem.table}", self.language)
        error = tr(problem.key, self.language, **problem.values)
        if problem.row is None:
            text = tr("portfolio.problem_no_row", self.language, table=name, error=error)
        else:
            table.selectRow(problem.row)
            text = tr(
                "portfolio.problem", self.language, table=name, row=problem.row + 1, error=error
            )
        self.message.setText(text)

    def _render(self) -> None:
        """Show both tables as read-only lists, in the user's language."""
        lang = self.language
        italian = lang == "it"
        funds = {i["isin"]: i["name"] for i in self.model.instruments if i["name"]}
        lists = (
            (self.transactions, TRANSACTION_SUMMARY,
             [transaction_cells(r, lang, funds) for r in self.model.transactions]),
            (self.instruments, INSTRUMENT_SUMMARY,
             [instrument_cells(i, lang) for i in self.model.instruments]),
        )  # fmt: skip
        for table, headers, rows in lists:
            table.clear()
            table.setColumnCount(len(headers))
            table.setHorizontalHeaderLabels([names[italian] for names in headers])
            table.setRowCount(len(rows))
            for r, cells in enumerate(rows):
                for c, text in enumerate(cells):
                    table.setItem(r, c, QTableWidgetItem(text))
            table.resizeColumnsToContents()
        self._render_blocks()
        self.benchmark_page.render_model()
        self.holdings_page.render_model()
        self.prices_page.render_model()
        self._enable()

    def _render_blocks(self) -> None:
        """Draw the blocks rows (editable) and each fund's suggestion (read-only)."""
        italian = self.language == "it"
        suggestions = self.model.suggestions()
        self._drawing = True
        try:
            self.blocks.clear()
            self.blocks.setColumnCount(len(BLOCK_HEADERS))
            self.blocks.setHorizontalHeaderLabels([names[italian] for names in BLOCK_HEADERS])
            self.blocks.setRowCount(len(self.model.blocks))
            for r, row in enumerate(self.model.blocks):
                for c, column in enumerate(_BLOCK_COLUMNS):
                    self.blocks.setItem(r, c, QTableWidgetItem(row[column]))
                text, reason = suggestions.get(row["holding"], ("", ""))
                cell = QTableWidgetItem(text)
                cell.setToolTip(reason)
                cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.blocks.setItem(r, len(_BLOCK_COLUMNS), cell)
            self.blocks.resizeColumnsToContents()
        finally:
            self._drawing = False

    def _enable(self) -> None:
        open_workspace = self.model.workspace.root is not None
        selected = self.model.selected is not None
        self.new_button.setEnabled(open_workspace)
        for button in (
            self.add_button,
            self.add_instrument_button,
            self.add_block_button,
            self.remove_button,
            self.start_button,
            self.save_button,
            self.report_button,
            self.explain_button,
        ):
            button.setEnabled(selected)
        self.benchmark_page.setEnabled(selected)
        self.holdings_page.setEnabled(selected)
        self.prices_page.setEnabled(selected)
