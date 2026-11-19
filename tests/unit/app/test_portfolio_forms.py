"""The Portfolios screen in words, without Qt (design note 14.6b, step R6)."""

from __future__ import annotations

import pytest

from qrlab.experiments.portfolios import INSTRUMENT_FIELDS, NATIVE_COLUMNS, TRANSACTION_KINDS
from qrlab.instruments.master import AssetClass, Distribution, InstrumentType, Replication
from qrlab_app.portfolio_forms import (
    CHOICES,
    INSTRUMENT_GROUPS,
    KIND_NAMES,
    FormField,
    blank_means,
    choice_name,
    field_label,
    group_name,
    instrument_cells,
    instrument_label,
    kind_from_name,
    kind_name,
    number_text,
    shown_instrument_value,
    stored_instrument_value,
    transaction_cells,
    transaction_fields,
)


def test_every_kind_has_a_name_both_ways() -> None:
    assert list(KIND_NAMES) == list(TRANSACTION_KINDS)
    assert kind_name("transfer_in", "it") == "Trasferimento in entrata"
    assert kind_name("buy", "en") == "Buy"
    assert kind_name("mystery", "it") == "mystery"
    assert kind_from_name("Cambio valuta", "it") == "fx_conversion"
    assert kind_from_name("Cambio valuta", "en") is None


def test_a_form_has_only_its_kinds_fields() -> None:
    assert transaction_fields("buy") == (
        FormField("trade_date", "date"),
        FormField("account", "text"),
        FormField("isin", "isin"),
        FormField("quantity", "number"),
        FormField("price", "number", "price_currency"),
        FormField("fees", "number", "fees_currency"),
        FormField("taxes", "number", "taxes_currency"),
        FormField("note", "text"),
    )
    fx = {f.column: f.currency for f in transaction_fields("fx_conversion")}
    assert fx["amount"] == "amount_currency"
    assert fx["fx_counter"] == "fx_counter_currency"
    assert "isin" not in fx
    assert {f.column: f.currency for f in transaction_fields("transfer_in")}["cost"] == (
        "cost_currency"
    )
    assert transaction_fields("mystery") == ()  # the library knows only id and kind for it


def test_labels_read_by_kind() -> None:
    assert field_label("buy", "price", "it") == "Prezzo per quota"
    assert field_label("transfer_in", "price", "it") == "Valore di mercato per quota"
    assert field_label("fx_conversion", "amount", "en") == "Amount sold"
    assert field_label("deposit", "amount", "en") == "Amount"
    assert field_label("split", "quantity", "it") == "Nuove quote per ogni quota vecchia"
    assert field_label("buy", "mystery", "it") == "mystery"


@pytest.mark.parametrize(
    ("typed", "written"),
    [
        ("1,5", "1.5"),  # the Italian decimal mark
        (" 12 ", "12"),
        ("12.75", "12.75"),
        ("1.234,5", "1.234,5"),  # ambiguous: left for the library to refuse
        ("1,234,5", "1,234,5"),
        ("abc", "abc"),
    ],
)
def test_numbers_as_the_file_writes_them(typed: str, written: str) -> None:
    assert number_text(typed) == written


def _row(**cells: str) -> dict[str, str]:
    return dict.fromkeys(NATIVE_COLUMNS, "") | cells


def test_the_list_shows_a_transaction_in_words() -> None:
    buy = _row(trade_date="2026-03-02", kind="buy", isin="IE0000000012", quantity="10.5",
               price="98.25", price_currency="EUR", fees="1", fees_currency="EUR", taxes="0",
               taxes_currency="EUR", note="first")  # fmt: skip
    funds = {"IE0000000012": "World equity ETF"}
    assert transaction_cells(buy, "it", funds) == [
        "02/03/2026", "Acquisto", "World equity ETF", "10,5", "98,25 EUR", "", "1 EUR",
        "0 EUR", "first",
    ]  # fmt: skip
    fx = _row(trade_date="2026-03-03", kind="fx_conversion", amount="1000", amount_currency="EUR",
              fx_counter="1080.5", fx_counter_currency="USD", fees="0", fees_currency="EUR",
              taxes="0", taxes_currency="EUR")  # fmt: skip
    assert transaction_cells(fx, "en", {})[5] == "1000 EUR \N{RIGHTWARDS ARROW} 1080.5 USD"
    unknown_fund = _row(kind="dividend", isin="XS0000000009", trade_date="soon")
    cells = transaction_cells(unknown_fund, "it", funds)
    assert cells[2] == "XS0000000009"  # no name: its ISIN
    assert cells[0] == "soon"  # not a date: as typed, refused on save
    assert transaction_cells(buy, "en", funds)[0] == "2026-03-02"


def test_what_a_blank_field_means() -> None:
    assert blank_means("ter", "it") == "Non noto"
    assert blank_means("hedged_to", "it") == "Nessuna"
    assert blank_means("hedged_to", "en") == "None"
    assert blank_means("name", "en") == ""


def test_a_funds_form_holds_every_field_once() -> None:
    fields = [name for _, names in INSTRUMENT_GROUPS for name in names]
    assert sorted(fields) == sorted(INSTRUMENT_FIELDS)
    assert len(fields) == len(set(fields))
    assert group_name("fund", "it") == "Il fondo"
    assert instrument_label("ter", "it") == "TER, % l'anno"


def test_the_choices_are_the_librarys_values() -> None:
    assert set(CHOICES["instrument_type"]) == {t.value for t in InstrumentType}
    assert set(CHOICES["asset_class"]) == {c.value for c in AssetClass}
    assert set(CHOICES["replication"]) == {r.value for r in Replication} | {"unknown"}
    assert set(CHOICES["distribution"]) == {d.value for d in Distribution} | {"unknown"}
    for values in CHOICES.values():
        for value in values:
            assert choice_name(value, "it") != value or value in ("etf", "etc")
    assert choice_name("mystery", "en") == "mystery"


@pytest.mark.parametrize(
    ("name", "stored", "language", "shown"),
    [
        ("ter", "0.0020", "it", "0,2"),  # a fraction in the file, a percentage on screen
        ("ter", "0.0007", "en", "0.07"),
        ("ter", "unknown", "it", ""),
        ("ter", "lots", "en", "lots"),  # not a number: shown as written
        ("domicile", "unknown", "it", ""),
        ("domicile", "IE", "it", "IE"),
        ("hedged_to", "none", "en", ""),
        ("hedged_to", "EUR", "en", "EUR"),
        ("fund_size", "unknown", "en", ""),
        ("name", "World equity", "en", "World equity"),
    ],
)
def test_a_fund_field_as_shown(name: str, stored: str, language: str, shown: str) -> None:
    assert shown_instrument_value(name, stored, language) == shown


@pytest.mark.parametrize(
    ("name", "shown", "stored"),
    [
        ("ter", "0,20", "0.002"),  # exactly: 0.20 % is 0.002, with no binary rounding
        ("ter", "0.07", "0.0007"),
        ("ter", "", "unknown"),
        ("ter", "lots", "lots"),  # refused by the library on save, with its message
        ("hedged_to", "", "none"),
        ("inception", " ", "unknown"),
        ("benchmark", "MSCI World", "MSCI World"),
        ("name", "", ""),  # a required field stays blank: the library says so on save
    ],
)
def test_a_fund_field_as_written(name: str, shown: str, stored: str) -> None:
    assert stored_instrument_value(name, shown, "it") == stored


def test_the_list_shows_a_fund_in_words() -> None:
    fields = dict.fromkeys(INSTRUMENT_FIELDS, "") | {
        "name": "World equity ETF", "isin": "IE0000000012", "instrument_type": "etf",
        "asset_class": "equity", "currency": "EUR", "ter": "0.0020",
    }  # fmt: skip
    assert instrument_cells(fields, "it") == [
        "World equity ETF", "IE0000000012", "ETF", "Azionario", "EUR", "0,2",
    ]  # fmt: skip
