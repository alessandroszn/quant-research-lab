"""The *What the funds hold* tab of *My funds* (design note 20.6, E): one row per fund.

The widget shows the holdings files of :class:`qrlab_app.portfolio.PortfolioViewModel` and lets
the user choose one for a fund. The library recognises the issuer, reads the date and adds up
the weights.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from qrlab.experiments.holdings_files import FundHoldings, known_issuers
from qrlab_app.display import date_text, share_text
from qrlab_app.portfolio import PortfolioViewModel
from qrlab_app.strings import tr
from qrlab_app.viewmodels import AppError
from qrlab_app.widgets import Dialogs

__all__ = ["HoldingsTab"]

_COLUMNS = ("fund", "issuer", "date", "count", "total")


class HoldingsTab(QWidget):
    """The funds of the selected portfolio, each with the file that lists its holdings."""

    def __init__(
        self,
        model: PortfolioViewModel,
        dialogs: Dialogs,
        language: str,
        *,
        on_message: Callable[[str], None],
    ) -> None:
        """Build the tab; ``on_message`` shows a line under the tabs."""
        super().__init__()
        self.model = model
        self.dialogs = dialogs
        self.language = language
        self.on_message = on_message
        self._rows: list[FundHoldings] = []
        hint = QLabel(tr("holdings.hint", language, issuers=", ".join(known_issuers())))
        hint.setWordWrap(True)
        hint.setProperty("role", "caption")
        self.funds = QTableWidget()
        self.funds.setAccessibleName(tr("portfolio.holdings", language))
        self.funds.verticalHeader().setVisible(False)
        self.funds.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.funds.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.funds.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.funds.currentCellChanged.connect(lambda *_: self._show_details())
        self.funds.doubleClicked.connect(lambda _: self.choose())
        self.choose_button = QPushButton(tr("holdings.choose", language))
        self.choose_button.clicked.connect(self.choose)
        self.details = QLabel("")
        self.details.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self.choose_button)
        row.addStretch(1)
        layout = QVBoxLayout(self)
        layout.addWidget(hint)
        layout.addWidget(self.funds, 1)
        layout.addWidget(self.details)
        layout.addLayout(row)
        self.render_model()

    def current(self) -> FundHoldings | None:
        """Return the fund of the current row."""
        row = self.funds.currentRow()
        return self._rows[row] if 0 <= row < len(self._rows) else None

    def select(self, isin: str) -> None:
        """Make a fund's row the current one."""
        for number, row in enumerate(self._rows):
            if row.isin == isin:
                self.funds.selectRow(number)

    def choose(self) -> None:
        """Ask for the current fund's file and show what the library recognises in it."""
        fund = self.current()
        if fund is None:
            self.on_message(tr("holdings.pick_fund", self.language))
            return
        if not fund.listed:
            return
        key = "holdings.pick_index" if fund.swap else "holdings.pick"
        path = self.dialogs.pick_file(tr(key, self.language, fund=fund.name or fund.isin))
        if path is None:
            return
        try:
            self.model.choose_holdings(fund.isin, path)
        except AppError as exc:
            self.on_message(exc.text(self.language))
            return
        self.render_model()
        self.on_message(tr("holdings.chosen", self.language))

    def remove_current(self) -> None:
        """Forget the current fund's file; a file already in the folder stays there."""
        fund = self.current()
        if fund is None or fund.choice is None:
            return
        kept = self.model.remove_holdings(fund.isin)
        self.render_model()
        self.on_message("" if kept is None else tr("holdings.kept", self.language, path=kept))

    def render_model(self) -> None:
        """Show the model's funds, keeping the current row."""
        chosen = self.current()
        self._rows = self.model.holdings_rows()
        lang = self.language
        self.funds.blockSignals(True)
        try:
            self.funds.clear()
            self.funds.setColumnCount(len(_COLUMNS))
            self.funds.setHorizontalHeaderLabels([tr(f"holdings.{c}", lang) for c in _COLUMNS])
            header = self.funds.horizontalHeader()
            header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            self.funds.setRowCount(len(self._rows))
            for r, row in enumerate(self._rows):
                cells = [row.name or row.isin, tr("holdings.none", lang), "", "", ""]
                if row.choice is not None:
                    cells[1:] = [
                        row.choice.issuer,
                        date_text(row.choice.as_of, lang),
                        str(row.choice.holdings),
                        share_text(row.choice.total_weight, lang),
                    ]
                for c, text in enumerate(cells):
                    item = QTableWidgetItem(text)
                    item.setToolTip(row.isin)
                    self.funds.setItem(r, c, item)
        finally:
            self.funds.blockSignals(False)
        if self._rows:
            self.select(chosen.isin if chosen is not None else self._rows[0].isin)
        self._show_details()

    def _show_details(self) -> None:
        """Say what the current fund's file holds, and what a swap fund needs."""
        lang = self.language
        fund = self.current()
        lines = []
        if fund is None:
            lines.append(tr("holdings.empty", lang))
        elif not fund.listed:
            lines.append(tr("holdings.unlisted", lang, isin=fund.isin))
        elif fund.swap:
            lines.append(
                tr("holdings.swap" if fund.choice is None else "holdings.swap_index", lang)
            )
        if fund is not None and fund.choice is not None:
            largest = ", ".join(
                f"{name} ({share_text(weight, lang)})" for name, weight in fund.choice.largest
            )
            lines.append(tr("holdings.largest", lang, holdings=largest))
        self.details.setText("\n".join(lines))
        self.choose_button.setEnabled(fund is not None and fund.listed)
