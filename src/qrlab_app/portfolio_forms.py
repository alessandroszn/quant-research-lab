"""The Portfolios screen in words: a form per transaction kind and per fund (14.6b, step R6).

Qt-free. A transaction kind's form shows only the columns the library says it uses
(:func:`qrlab.experiments.portfolios.kind_columns`), in the user's language, with each amount
next to its currency. A fund's form groups its facts (identity, the fund, where they come from)
and offers the library's values as choices. The files keep the library's text: dot decimals,
TER as a fraction, ``unknown`` and ``none``; what is typed is turned into that text here and
checked by the library on save, as before.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation

from qrlab.experiments.portfolios import kind_columns

__all__ = [
    "CHOICES",
    "INSTRUMENT_GROUPS",
    "INSTRUMENT_SUMMARY",
    "KIND_NAMES",
    "TRANSACTION_SUMMARY",
    "FormField",
    "blank_means",
    "choice_name",
    "field_label",
    "group_name",
    "instrument_cells",
    "instrument_label",
    "kind_from_name",
    "kind_name",
    "number_text",
    "shown_instrument_value",
    "stored_instrument_value",
    "transaction_cells",
    "transaction_fields",
]

KIND_NAMES: Mapping[str, tuple[str, str]] = {
    "deposit": ("Deposit", "Versamento"),
    "withdrawal": ("Withdrawal", "Prelievo"),
    "buy": ("Buy", "Acquisto"),
    "sell": ("Sell", "Vendita"),
    "dividend": ("Dividend", "Dividendo"),
    "interest": ("Interest", "Interessi"),
    "fee": ("Fee", "Commissione"),
    "tax": ("Tax", "Imposta"),
    "fx_conversion": ("Currency exchange", "Cambio valuta"),
    "transfer_in": ("Transfer in", "Trasferimento in entrata"),
    "transfer_out": ("Transfer out", "Trasferimento in uscita"),
    "split": ("Split", "Frazionamento"),
}
"""Transaction kind -> its name (English, Italian), in the order the choice offers them."""

_LABELS: Mapping[str, tuple[str, str]] = {
    "trade_date": ("Date", "Data"),
    "account": ("Account", "Conto"),
    "isin": ("Fund", "Fondo"),
    "quantity": ("Units", "Quote"),
    "price": ("Price per unit", "Prezzo per quota"),
    "cost": ("Original cost per unit (optional)", "Costo originario per quota (facoltativo)"),
    "amount": ("Amount", "Importo"),
    "fees": ("Fees", "Commissioni"),
    "taxes": ("Taxes", "Imposte"),
    "fx_counter": ("Amount received", "Importo ricevuto"),
    "note": ("Note", "Nota"),
}
_KIND_LABELS: Mapping[tuple[str, str], tuple[str, str]] = {
    ("fx_conversion", "amount"): ("Amount sold", "Importo venduto"),
    ("transfer_in", "price"): ("Market value per unit", "Valore di mercato per quota"),
    ("transfer_out", "price"): ("Market value per unit", "Valore di mercato per quota"),
    ("split", "quantity"): ("New units per old unit", "Nuove quote per ogni quota vecchia"),
}
_CONTROLS = {
    "trade_date": "date",
    "isin": "isin",
    "quantity": "number",
    "price": "number",
    "cost": "number",
    "amount": "number",
    "fees": "number",
    "taxes": "number",
    "fx_counter": "number",
}


@dataclass(frozen=True)
class FormField:
    """One row of a form: the column it writes, how it is typed, and its currency's column."""

    column: str
    control: str  # "date", "number", "isin", "choice" or "text"
    currency: str | None = None


def kind_name(kind: str, language: str) -> str:
    """Return a transaction kind by its name; an unknown kind as it is written."""
    names = KIND_NAMES.get(kind)
    return kind if names is None else names[language == "it"]


def kind_from_name(name: str, language: str) -> str | None:
    """Return the kind a name stands for, or ``None``."""
    return next((k for k, names in KIND_NAMES.items() if names[language == "it"] == name), None)


def transaction_fields(kind: str) -> tuple[FormField, ...]:
    """Return a kind's form: its columns but ``id`` and ``kind``, each with its currency."""
    columns = kind_columns(kind)
    return tuple(
        FormField(
            column,
            _CONTROLS.get(column, "text"),
            f"{column}_currency" if f"{column}_currency" in columns else None,
        )
        for column in columns
        if column not in ("id", "kind") and not column.endswith("_currency")
    )


def field_label(kind: str, column: str, language: str) -> str:
    """Return a column's label in a kind's form (a few read differently for some kinds)."""
    names = _KIND_LABELS.get((kind, column)) or _LABELS.get(column)
    return column if names is None else names[language == "it"]


def number_text(text: str) -> str:
    """Return a typed number as the file writes it: ``1,5`` -> ``1.5``; anything else as is.

    Only a single comma with no dot is read as the decimal mark; ``1.234,5`` is left for the
    library to refuse, rather than guessed.
    """
    stripped = text.strip()
    if stripped.count(",") == 1 and "." not in stripped:
        return stripped.replace(",", ".")
    return stripped


def _shown_date(text: str, language: str) -> str:
    """Write an ISO date as the language does (``02/01/2026`` in Italian); else as it is."""
    try:
        day = date.fromisoformat(text)
    except ValueError:
        return text
    return day.strftime("%d/%m/%Y") if language == "it" else text


def _shown_number(text: str, language: str) -> str:
    return text.replace(".", ",") if language == "it" else text


def _money(value: str, currency: str, language: str) -> str:
    return f"{_shown_number(value, language)} {currency}".strip() if value else ""


TRANSACTION_SUMMARY: tuple[tuple[str, str], ...] = (
    ("Date", "Data"),
    ("Kind", "Tipo"),
    ("Fund", "Fondo"),
    ("Units", "Quote"),
    ("Price", "Prezzo"),
    ("Amount", "Importo"),
    ("Fees", "Commissioni"),
    ("Taxes", "Imposte"),
    ("Note", "Nota"),
)
"""The read-only list's columns (English, Italian)."""


def transaction_cells(row: Mapping[str, str], language: str, funds: Mapping[str, str]) -> list[str]:
    """Return a transaction as the list shows it; ``funds`` maps an ISIN to the fund's name."""
    amount = _money(row["amount"], row["amount_currency"], language)
    if row["fx_counter"]:
        received = _money(row["fx_counter"], row["fx_counter_currency"], language)
        amount = f"{amount} \N{RIGHTWARDS ARROW} {received}"
    return [
        _shown_date(row["trade_date"], language),
        kind_name(row["kind"], language),
        funds.get(row["isin"], row["isin"]),
        _shown_number(row["quantity"], language),
        _money(row["price"], row["price_currency"], language),
        amount,
        _money(row["fees"], row["fees_currency"], language),
        _money(row["taxes"], row["taxes_currency"], language),
        row["note"],
    ]


# ------------------------------------------------------------------------------ the funds
INSTRUMENT_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("identity", ("isin", "name", "instrument_type", "asset_class", "currency", "domicile")),
    (
        "fund",
        ("replication", "distribution", "ter", "hedged_to", "benchmark", "inception", "fund_size"),
    ),
    ("record", ("as_of", "source")),
)
"""A fund's form: its groups and their fields, in order (every instrument field once)."""

_GROUP_NAMES = {
    "identity": ("Identity", "Identità"),
    "fund": ("The fund", "Il fondo"),
    "record": ("Where the facts come from", "Da dove vengono i dati"),
}
_INSTRUMENT_LABELS: Mapping[str, tuple[str, str]] = {
    "isin": ("ISIN", "ISIN"),
    "name": ("Name", "Nome"),
    "instrument_type": ("Type", "Tipo"),
    "asset_class": ("Asset class", "Classe di attivo"),
    "currency": ("Currency", "Valuta"),
    "domicile": ("Domicile (country code, e.g. IE)", "Domicilio (codice del paese, es. IE)"),
    "replication": ("Replication", "Replica"),
    "distribution": ("Income", "Proventi"),
    "ter": ("TER, % a year", "TER, % l'anno"),
    "hedged_to": ("Currency hedged to", "Valuta di copertura"),
    "benchmark": ("Index tracked", "Indice replicato"),
    "inception": ("Launch date", "Data di lancio"),
    "fund_size": ("Fund size (amount and currency)", "Patrimonio del fondo (importo e valuta)"),
    "as_of": ("Checked on", "Verificato il"),
    "source": ("Source (e.g. KID 2026-03)", "Fonte (es. KID 2026-03)"),
}

CHOICES: Mapping[str, tuple[str, ...]] = {
    "instrument_type": ("etf", "etc", "stock", "bond", "fund", "cash"),
    "asset_class": (
        "equity",
        "fixed_income",
        "money_market",
        "commodity",
        "real_estate",
        "multi_asset",
        "cash",
        "other",
    ),
    "replication": ("unknown", "physical_full", "physical_sampling", "synthetic"),
    "distribution": ("unknown", "accumulating", "distributing"),
}
"""A fund's fields chosen from the library's values (``unknown`` where it may be unknown)."""

_CHOICE_NAMES: Mapping[str, tuple[str, str]] = {
    "etf": ("ETF", "ETF"),
    "etc": ("ETC", "ETC"),
    "stock": ("Stock", "Azione"),
    "bond": ("Bond", "Obbligazione"),
    "fund": ("Fund", "Fondo"),
    "cash": ("Cash", "Liquidità"),
    "equity": ("Equity", "Azionario"),
    "fixed_income": ("Fixed income", "Obbligazionario"),
    "money_market": ("Money market", "Monetario"),
    "commodity": ("Commodities", "Materie prime"),
    "real_estate": ("Real estate", "Immobiliare"),
    "multi_asset": ("Multi-asset", "Multi-asset"),
    "other": ("Other", "Altro"),
    "physical_full": ("Physical, full", "Fisica completa"),
    "physical_sampling": ("Physical, sampled", "Fisica a campione"),
    "synthetic": ("Synthetic", "Sintetica"),
    "accumulating": ("Accumulating", "Ad accumulazione"),
    "distributing": ("Distributing", "A distribuzione"),
    "unknown": ("Not known", "Non noto"),
}

_EMPTY_IS = {
    "domicile": "unknown",
    "benchmark": "unknown",
    "inception": "unknown",
    "fund_size": "unknown",
    "ter": "unknown",
    "hedged_to": "none",
}
"""Fields left blank in the form, and the word the file writes for them."""


def blank_means(name: str, language: str) -> str:
    """Say what a blank field means (*not known*, or *none* for the hedging); else nothing."""
    word = _EMPTY_IS.get(name)
    if word is None:
        return ""
    return choice_name(word, language) if word == "unknown" else _NONE[language == "it"]


_NONE = ("None", "Nessuna")


def group_name(group: str, language: str) -> str:
    """Return a group of a fund's form by its name."""
    return _GROUP_NAMES[group][language == "it"]


def instrument_label(name: str, language: str) -> str:
    """Return a fund field's label."""
    return _INSTRUMENT_LABELS[name][language == "it"]


def choice_name(value: str, language: str) -> str:
    """Return a choice by its name; an unknown value as it is written."""
    names = _CHOICE_NAMES.get(value)
    return value if names is None else names[language == "it"]


def shown_instrument_value(name: str, stored: str, language: str) -> str:
    """Return a fund field as the form shows it: blank for unknown, TER in percent."""
    if _EMPTY_IS.get(name) == stored:
        return ""
    if name == "ter":
        try:
            return _shown_number(format((Decimal(stored) * 100).normalize(), "f"), language)
        except InvalidOperation:
            return stored  # not a number: shown as written, refused on save
    return stored


def stored_instrument_value(name: str, shown: str, language: str) -> str:
    """Return what the file writes for a field as typed: the inverse of the shown value.

    The TER is typed in percent (``0,20``) and written as a fraction (``0.002``), exactly.
    """
    text = shown.strip()
    if not text and name in _EMPTY_IS:
        return _EMPTY_IS[name]
    if name == "ter":
        try:
            return format(Decimal(number_text(text)) / 100, "f")
        except InvalidOperation:
            return text  # refused by the library on save, with its message
    return text


INSTRUMENT_SUMMARY: tuple[tuple[str, str], ...] = (
    ("Name", "Nome"),
    ("ISIN", "ISIN"),
    ("Type", "Tipo"),
    ("Asset class", "Classe di attivo"),
    ("Currency", "Valuta"),
    ("TER, % a year", "TER, % l'anno"),
)
"""The funds' read-only list's columns (English, Italian)."""


def instrument_cells(fields: Mapping[str, str], language: str) -> list[str]:
    """Return a fund as the list shows it."""
    return [
        fields["name"],
        fields["isin"],
        choice_name(fields["instrument_type"], language),
        choice_name(fields["asset_class"], language),
        fields["currency"],
        shown_instrument_value("ter", fields["ter"], language),
    ]
