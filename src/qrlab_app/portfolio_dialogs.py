"""The forms of the Portfolios screen: one per transaction kind, one per fund (14.6b, R6).

A transaction's form shows only the fields its kind uses, each amount next to its currency, the
date with a calendar and the fund chosen among the portfolio's funds. A fund's form groups its
facts and offers the library's values as choices. What they return is the files' text
(:mod:`qrlab_app.portfolio_forms`); the library checks it on save.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date

from PySide6.QtCore import QDate
from PySide6.QtWidgets import (
    QComboBox,
    QDateEdit,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

from qrlab_app.portfolio_forms import (
    CHOICES,
    INSTRUMENT_GROUPS,
    blank_means,
    choice_name,
    field_label,
    group_name,
    instrument_label,
    kind_name,
    number_text,
    shown_instrument_value,
    stored_instrument_value,
    transaction_fields,
)

__all__ = ["CURRENCIES", "InstrumentDialog", "TransactionDialog"]

CURRENCIES = ("EUR", "USD", "GBP", "CHF", "JPY")
"""Offered first in every currency box; any other ISO code can be typed."""


def _buttons(dialog: QDialog) -> QDialogButtonBox:
    box = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
    )
    box.accepted.connect(dialog.accept)
    box.rejected.connect(dialog.reject)
    return box


def _currency_box(current: str, offered: Sequence[str]) -> QComboBox:
    box = QComboBox()
    box.setEditable(True)
    for code in dict.fromkeys([*offered, *CURRENCIES]):
        box.addItem(code)
    box.setCurrentText(current)
    return box


class TransactionDialog(QDialog):
    """A transaction of one kind: only its fields, in the user's language."""

    def __init__(
        self,
        kind: str,
        cells: Mapping[str, str],
        funds: Sequence[tuple[str, str]],
        language: str,
        today: date,
    ) -> None:
        """Show ``cells`` (a row of the file); ``funds`` are the portfolio's (ISIN, name)."""
        super().__init__()
        self.kind = kind
        self.setWindowTitle(kind_name(kind, language))
        self.fields: dict[str, QWidget] = {}  # column -> its widget
        self.currencies: dict[str, QComboBox] = {}  # currency column -> its box
        # The row's own currencies first (the portfolio's, from the draft), then the usual ones.
        columns = ("price_currency", "amount_currency", "fees_currency")
        offered = [code for code in dict.fromkeys(cells.get(c, "") for c in columns) if code]
        form = QFormLayout()
        for field in transaction_fields(kind):
            text = cells.get(field.column, "")
            widget: QWidget
            if field.control == "date":
                edit = QDateEdit()
                edit.setCalendarPopup(True)
                edit.setDisplayFormat("yyyy-MM-dd")
                try:
                    day = date.fromisoformat(text)
                except ValueError:
                    day = today
                edit.setDate(QDate(day.year, day.month, day.day))
                widget = edit
            elif field.control == "isin":
                box = QComboBox()
                for isin, name in funds:
                    box.addItem(f"{name} ({isin})", isin)
                if text and box.findData(text) < 0:
                    box.addItem(text, text)  # a fund no longer in the list keeps its ISIN
                if text:
                    box.setCurrentIndex(box.findData(text))
                widget = box
            else:
                line = QLineEdit(
                    text.replace(".", ",") if field.control == "number" and language == "it"
                    else text
                )  # fmt: skip
                widget = line
            self.fields[field.column] = widget
            if field.currency is None:
                form.addRow(field_label(kind, field.column, language), widget)
                continue
            currency = _currency_box(cells.get(field.currency, ""), offered)
            self.currencies[field.currency] = currency
            row = QHBoxLayout()
            row.addWidget(widget, 1)
            row.addWidget(currency)
            form.addRow(field_label(kind, field.column, language), row)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(_buttons(self))

    def values(self) -> dict[str, str]:
        """Return the form as the file's text: ISO dates, dot decimals, currency codes."""
        out: dict[str, str] = {}
        for field in transaction_fields(self.kind):
            widget = self.fields[field.column]
            if isinstance(widget, QDateEdit):
                out[field.column] = widget.date().toString("yyyy-MM-dd")
            elif isinstance(widget, QComboBox):
                out[field.column] = str(widget.currentData() or "")
            else:
                assert isinstance(widget, QLineEdit)
                text = widget.text()
                out[field.column] = number_text(text) if field.control == "number" else text
            if field.currency is not None:
                code = self.currencies[field.currency].currentText().strip().upper()
                if not out[field.column]:
                    out[field.currency] = ""  # no amount, no currency (as the file writes it)
                elif code:
                    out[field.currency] = code
                # An amount with no currency leaves it to the model: a cost takes the price's.
        return out


class InstrumentDialog(QDialog):
    """A fund's facts, grouped: identity, the fund, where they come from."""

    def __init__(self, fields: Mapping[str, str], language: str, title: str) -> None:
        """Show an instrument's text fields."""
        super().__init__()
        self.setWindowTitle(title)
        self.language = language
        self.widgets: dict[str, QComboBox | QLineEdit] = {}
        self._shown: dict[str, str] = {}
        layout = QVBoxLayout(self)
        for group, names in INSTRUMENT_GROUPS:
            box = QGroupBox(group_name(group, language))
            form = QFormLayout(box)
            for name in names:
                stored = fields.get(name, "")
                widget: QComboBox | QLineEdit
                if name in CHOICES:
                    combo = QComboBox()
                    for value in CHOICES[name]:
                        combo.addItem(choice_name(value, language), value)
                    if stored and combo.findData(stored) < 0:
                        combo.addItem(stored, stored)  # a value the library will refuse
                    combo.setCurrentIndex(max(combo.findData(stored), 0) if stored else -1)
                    widget = combo
                    self._shown[name] = stored
                else:
                    widget = QLineEdit(shown_instrument_value(name, stored, language))
                    widget.setPlaceholderText(blank_means(name, language))  # what blank means
                    self._shown[name] = widget.text()
                self.widgets[name] = widget
                form.addRow(instrument_label(name, language), widget)
            layout.addWidget(box)
        layout.addWidget(_buttons(self))

    def values(self) -> dict[str, str]:
        """Return the fields that changed, as the file writes them.

        Unchanged fields are left out, so opening a fund and pressing OK changes nothing
        (``0.0020`` is not rewritten as ``0.002``).
        """
        out = {}
        for name, widget in self.widgets.items():
            if isinstance(widget, QComboBox):
                value = str(widget.currentData() or "")
                if value != self._shown[name]:
                    out[name] = value
            elif widget.text() != self._shown[name]:
                out[name] = stored_instrument_value(name, widget.text(), self.language)
        return out
