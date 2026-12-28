"""The *Prices* tab of *My funds* (design note 22.20, A): one row per fund and its price files.

The widget shows :meth:`qrlab_app.portfolio.PortfolioViewModel.price_rows` and lets the user
choose a downloaded file for a fund. The library recognises the file, joins it to the older ones
and says whether the prices are enough. Reading a file for the first time can take a second, so
the table is drawn only when it is seen.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtGui import QShowEvent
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

from qrlab.experiments.price_files import (
    ENOUGH_MONTHS,
    MAX_PRICE_AGE_DAYS,
    MAX_PRICE_GAP_DAYS,
    FundPrices,
    known_price_sources,
)
from qrlab_app.display import date_text, share_text
from qrlab_app.portfolio import PortfolioViewModel
from qrlab_app.strings import tr
from qrlab_app.viewmodels import AppError
from qrlab_app.widgets import Dialogs

__all__ = ["PricesTab"]

_COLUMNS = ("fund", "source", "currency", "first", "last", "days", "paid")


class PricesTab(QWidget):
    """The funds of the selected portfolio, each with its price files."""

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
        self._rows: list[FundPrices] = []
        hint = QLabel(tr("prices.hint", language, sources=", ".join(known_price_sources())))
        hint.setWordWrap(True)
        hint.setProperty("role", "caption")
        self.funds = QTableWidget()
        self.funds.setAccessibleName(tr("portfolio.prices", language))
        self.funds.verticalHeader().setVisible(False)
        self.funds.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.funds.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.funds.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.funds.currentCellChanged.connect(lambda *_: self._show_details())
        self.funds.doubleClicked.connect(lambda _: self.choose())
        self.choose_button = QPushButton(tr("prices.choose", language))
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
        self._show_details()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt's name
        """Draw the table when the tab is opened."""
        super().showEvent(event)
        self.draw()

    def current(self) -> FundPrices | None:
        """Return the fund of the current row."""
        row = self.funds.currentRow()
        return self._rows[row] if 0 <= row < len(self._rows) else None

    def select(self, isin: str) -> None:
        """Make a fund's row the current one."""
        for number, row in enumerate(self._rows):
            if row.isin == isin:
                self.funds.selectRow(number)

    def choose(self) -> None:
        """Ask for the current fund's file and show what the library reads in it."""
        fund = self.current()
        if fund is None:
            self.on_message(tr("holdings.pick_fund", self.language))
            return
        if not fund.listed:
            return
        path = self.dialogs.pick_file(tr("prices.pick", self.language, fund=fund.name or fund.isin))
        if path is None:
            return
        try:
            self.model.choose_prices(fund.isin, path, self.language)
        except AppError as exc:
            self.on_message(exc.text(self.language))
            return
        self.draw()
        added = fund.choice is not None
        self.on_message(tr("prices.added" if added else "prices.chosen", self.language))

    def remove_current(self) -> None:
        """Forget the current fund's files; those already in the folder stay there."""
        fund = self.current()
        if fund is None or fund.choice is None:
            return
        kept = self.model.remove_prices(fund.isin)
        self.draw()
        self.on_message(tr("prices.kept", self.language) if kept else "")

    def render_model(self) -> None:
        """Show the model's funds, when the tab is seen: otherwise as soon as it is."""
        if self.isVisible():
            self.draw()

    def draw(self) -> None:
        """Draw the model's funds, keeping the current row."""
        chosen = self.current()
        self._rows = self.model.price_rows()
        lang = self.language
        self.funds.blockSignals(True)
        try:
            self.funds.clear()
            self.funds.setColumnCount(len(_COLUMNS))
            self.funds.setHorizontalHeaderLabels([tr(f"prices.{c}", lang) for c in _COLUMNS])
            header = self.funds.horizontalHeader()
            header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            self.funds.setRowCount(len(self._rows))
            for r, row in enumerate(self._rows):
                for c, text in enumerate(self._cells(row)):
                    item = QTableWidgetItem(text)
                    item.setToolTip(row.isin)
                    self.funds.setItem(r, c, item)
        finally:
            self.funds.blockSignals(False)
        if self._rows:
            self.select(chosen.isin if chosen is not None else self._rows[0].isin)
        self._show_details()

    def _cells(self, row: FundPrices) -> list[str]:
        lang = self.language
        if row.choice is None:
            none = tr("holdings.none", lang)
            return [row.name or row.isin, none, *[""] * (len(_COLUMNS) - 2)]
        return [
            row.name or row.isin,
            row.choice.source,
            row.choice.currency,
            "" if row.first is None else date_text(row.first, lang),
            "" if row.last is None else date_text(row.last, lang),
            str(row.days),
            "" if row.paid_gap is None else share_text(row.paid_gap, lang),
        ]

    def _show_details(self) -> None:
        """Say what is wrong with the current fund's prices, and what to do about it."""
        lang = self.language
        fund = self.current()
        self.choose_button.setEnabled(fund is not None and fund.listed)
        if fund is None:
            self.details.setText(tr("holdings.empty", lang))
            return
        lines = []
        if not fund.listed:
            lines.append(tr("holdings.unlisted", lang, isin=fund.isin))
        if fund.choice is not None and fund.choice.name:
            files = len(fund.choice.files)
            key = "prices.named" if files == 1 else "prices.named_files"
            lines.append(tr(key, lang, name=fund.choice.name, files=files))
        if fund.problem and fund.problem_day is not None:
            lines.append(tr(f"prices.{fund.problem}", lang, days=MAX_PRICE_AGE_DAYS,
                            gap=MAX_PRICE_GAP_DAYS,
                            day=date_text(fund.problem_day, lang)))  # fmt: skip
        elif fund.left_out:
            lines.append(tr("prices.left_out", lang, count=fund.left_out, days=MAX_PRICE_AGE_DAYS))
        if fund.far_from_paid and fund.paid_gap is not None and fund.paid_on is not None:
            lines.append(tr("prices.far", lang, gap=share_text(fund.paid_gap, lang),
                            day=date_text(fund.paid_on, lang)))  # fmt: skip
        if fund.days and not fund.enough_months:
            lines.append(tr("prices.months", lang, months=fund.months, needed=ENOUGH_MONTHS))
        elif fund.days and not fund.problem and not fund.far_from_paid:
            lines.append(tr("prices.enough", lang, months=fund.months))
        self.details.setText("\n".join(lines))
