"""The price files of a portfolio's folder (design note 22.20); every file is made up.

By hand: 10 units of the fund bought at 100 on Thursday 17 December 2026, when the file says 98:
the price paid is 100 / 98 - 1 = 2.04 % away.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.data import load_csv_mapping
from qrlab.experiments.price_files import (
    PRICES_FILE,
    FundPrices,
    PriceChoice,
    PriceFileError,
    PriceProblem,
    check_price_choices,
    choose_prices,
    daily_checks,
    fund_prices,
    known_price_sources,
    price_inputs,
    read_price_choices,
    write_price_choices,
)
from qrlab.portfolio import NATIVE_COLUMNS
from support.price_files import amundi_prices, euronext_prices, ishares_prices, vanguard_prices

X, Y = "IE0000000012", "IE0000000020"
OLD = {"2026-12-16": 97.0, "2026-12-17": 98.0, "2026-12-18": 102.0}
NEW = {"2026-12-18": 102.0, "2026-12-21": 101.0, "2026-12-22": 103.0}
Row = dict[str, str]


def _now() -> datetime:
    return datetime(2026, 12, 27, tzinfo=UTC)


def _fund(isin: str = X, currency: str = "EUR") -> Row:
    unknown = dict.fromkeys(
        ("domicile", "replication", "ter", "benchmark", "inception", "fund_size"), "unknown"
    )
    return {"isin": isin, "name": f"Fund {isin[-2:]}", "instrument_type": "etf",
            "asset_class": "equity", "currency": currency, "as_of": "2026-01-01",
            "source": "synthetic", "distribution": "accumulating", "hedged_to": "none",
            **unknown}  # fmt: skip


def _row(number: int, day: str, kind: str, **cells: str) -> Row:
    given = {"id": f"t{number}", "trade_date": day, "kind": kind, "account": "main", "fees": "0",
             "fees_currency": "EUR", "taxes": "0", "taxes_currency": "EUR", **cells}  # fmt: skip
    return {name: given.get(name, "") for name in NATIVE_COLUMNS}


def _trade(number: int, day: str, kind: str = "buy", isin: str = X, price: str = "100",
           currency: str = "EUR", units: str = "10") -> Row:  # fmt: skip
    return _row(number, day, kind, isin=isin, quantity=units, price=price, price_currency=currency)


def _deposit(number: int, day: str) -> Row:
    return _row(number, day, "deposit", amount="5000", amount_currency="EUR")


BOUGHT = [_deposit(1, "2026-12-17"), _trade(2, "2026-12-17")]


def _file(tmp: Path, content: bytes, name: str = "Historical data.XLSX") -> Path:
    path = tmp / name
    path.write_bytes(content)
    return path


def _choose(tmp: Path, content: bytes, *, fund: Row | None = None, rows: list[Row] | None = None,
            chosen: PriceChoice | None = None) -> PriceChoice:  # fmt: skip
    return choose_prices(_file(tmp, content), fund or _fund(), BOUGHT if rows is None else rows,
                         folder=tmp / "mine", chosen=chosen)  # fmt: skip


def _look(tmp: Path, rows: list[Row], *files: tuple[str, Mapping[str, float]]) -> list[FundPrices]:
    """Return the two funds with these prices."""
    choices = {
        isin: _choose(tmp, euronext_prices(prices), fund=_fund(isin)) for isin, prices in files
    }
    return fund_prices(tmp / "mine", rows, [_fund(X), _fund(Y)], choices, now=_now)


# -------------------------------------------------------------------------------- choosing
def test_the_sources_by_name() -> None:
    names = ("Amundi ETF", "Euronext (Borsa Italiana)", "iShares (BlackRock)", "Vanguard (Europe)")
    assert known_price_sources() == names


def test_a_file_is_chosen_and_nothing_is_written(tmp_path: Path) -> None:
    choice = _choose(tmp_path, euronext_prices(OLD))
    assert (choice.source, choice.currency) == ("Euronext (Borsa Italiana)", "EUR")
    (item,) = choice.files
    assert (item.file, item.first, item.last) == (
        f"prices/{X}-2026-12-18.xlsx", date(2026, 12, 16), date(2026, 12, 18),
    )  # fmt: skip
    assert not (tmp_path / "mine").exists()


def test_the_currency_is_the_one_the_fund_was_bought_in(tmp_path: Path) -> None:
    both = vanguard_prices({"2026-12-18": 90.0}, OLD)
    assert _choose(tmp_path, both).layout == "vanguard_prices_market_eur"
    dollars = [_trade(1, "2026-12-17", currency="USD")]
    assert _choose(tmp_path, both, rows=dollars).layout == "vanguard_prices_nav_usd"
    # Never traded: the fund's own currency
    held = _choose(tmp_path, both, fund=_fund(currency="USD"), rows=[])
    assert held.currency == "USD"
    with pytest.raises(PriceFileError, match="is in USD, the fund was bought in EUR") as caught:
        _choose(tmp_path, ishares_prices(OLD, isin=X))
    assert (caught.value.reason, caught.value.facts) == ("currency", {"has": "USD", "need": "EUR"})


def test_another_funds_file_is_refused(tmp_path: Path) -> None:
    assert _choose(tmp_path, amundi_prices(OLD, isin=X)).name == "Example UCITS ETF Acc"
    with pytest.raises(PriceFileError) as caught:
        _choose(tmp_path, amundi_prices(OLD, isin=Y, name="Bonds"))
    assert (caught.value.reason, caught.value.facts) == ("isin", {"stated": Y, "name": "Bonds"})
    with pytest.raises(PriceFileError, match="no known layout") as caught:
        _choose(tmp_path, b"a,b\n1,2\n")
    assert caught.value.reason == "unknown"


# --------------------------------------------------------------------------- more files
def test_a_newer_file_continues_the_older(tmp_path: Path) -> None:
    old = _choose(tmp_path, euronext_prices(OLD))
    both = _choose(tmp_path, euronext_prices(NEW, code="NEWNAME"), chosen=old)
    assert [f.last for f in both.files] == [date(2026, 12, 18), date(2026, 12, 22)]
    assert both.name == "NEWNAME Historical price"  # the newest file's
    new = _choose(tmp_path, euronext_prices(NEW, code="NEWNAME"))
    assert _choose(tmp_path, euronext_prices(OLD), chosen=new) == both  # whatever the order
    (row,) = (r for r in fund_prices(tmp_path / "mine", BOUGHT, [_fund()], {X: both}, now=_now))
    assert (row.first, row.last, row.days) == (date(2026, 12, 16), date(2026, 12, 22), 5)


@pytest.mark.parametrize(
    ("content", "reason", "match"),
    [
        (euronext_prices(OLD), "known", "already chosen"),
        (euronext_prices({"2026-12-21": 101.0}), "apart", "shares no day"),
        (euronext_prices({"2026-12-18": 51.0}), "differs", "2026-12-18: 102 and 51"),
        (amundi_prices(NEW, isin=X), "source", "has files of Euronext"),
    ],
)
def test_a_file_that_does_not_continue_the_others(
    tmp_path: Path, content: bytes, reason: str, match: str
) -> None:
    old = _choose(tmp_path, euronext_prices(OLD))
    with pytest.raises(PriceFileError, match=match) as caught:
        _choose(tmp_path, content, chosen=old)
    assert caught.value.reason == reason


# ------------------------------------------------------------------------------ the folder
def _saved(tmp: Path) -> tuple[Path, dict[str, PriceChoice]]:
    folder = tmp / "mine"
    old = _choose(tmp, euronext_prices(OLD))
    write_price_choices(folder, {X: old})
    both = _choose(tmp, euronext_prices(NEW), chosen=read_price_choices(folder)[X])
    write_price_choices(folder, {X: both, Y: _choose(tmp, euronext_prices(OLD), fund=_fund(Y))})
    return folder, read_price_choices(folder)


def test_written_unchanged_and_read_back(tmp_path: Path) -> None:
    folder, read = _saved(tmp_path)
    assert [f.file for f in read[X].files] == [
        f"prices/{X}-2026-12-18.xlsx", f"prices/{X}-2026-12-22.xlsx",
    ]  # fmt: skip
    assert (folder / read[X].files[1].file).stat().st_size > 0
    assert check_price_choices(folder, [_fund(X), _fund(Y)], read) is None
    before = (folder / PRICES_FILE).read_bytes()
    write_price_choices(folder, read)  # saving again changes nothing
    assert (folder / PRICES_FILE).read_bytes() == before
    write_price_choices(folder, {})
    assert read_price_choices(folder) == {}
    assert (folder / read[X].files[0].file).is_file()  # the files stay


def test_what_an_analysis_is_given(tmp_path: Path) -> None:
    folder, read = _saved(tmp_path)
    given = price_inputs(folder, read)
    assert given.main == (folder / f"prices/{X}-2026-12-18.xlsx", folder / f"prices/{X}.toml")
    assert set(given.files) == set(given.mappings) == {f"{X}_2", Y}
    assert given.mappings[f"{X}_2"] == folder / f"prices/{X}.toml"
    mapping = load_csv_mapping(folder / f"prices/{Y}.toml")
    assert [c.instrument for c in mapping.columns.values()] == [Y]
    assert price_inputs(folder, read) == given  # the mappings are written once
    assert price_inputs(folder, {}).main is None


def test_files_that_can_no_longer_be_used(tmp_path: Path) -> None:
    folder, read = _saved(tmp_path)
    funds = [_fund(X), _fund(Y)]
    assert check_price_choices(folder, [_fund(X)], read) == PriceProblem(Y, "no_fund")
    odd = {X: replace(read[X], layout="gone")}
    assert check_price_choices(folder, funds, odd) == PriceProblem(X, "layout")
    assert odd[X].source == "gone"
    path = folder / read[X].files[0].file
    path.write_bytes(euronext_prices({"2026-12-18": 5.0}))
    assert check_price_choices(folder, funds, read) == PriceProblem(X, "changed")
    path.unlink()
    assert check_price_choices(folder, funds, read) == PriceProblem(X, "missing")
    row = fund_prices(folder, BOUGHT, funds, read, now=_now)[0]
    assert (row.days, row.problem) == (0, "")  # the check above says why


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (('name = "TESTETFMI Historical price"', 'title = "x"'), "needs exactly"),
        (("prices/", "../"), "must be in prices/"),
        (("prices/", "prices/..\\\\"), "must be in prices/"),  # a folder on Windows only
        (("first = 2026-12-16", 'first = "x"'), "must be dates"),
        (("sha256", "digest"), "a file of"),
        ((X, "IE0000000013"), "ISIN"),
    ],
)
def test_a_folder_file_changed_by_hand(tmp_path: Path, change: tuple[str, str], match: str) -> None:
    write_price_choices(tmp_path, {X: _choose(tmp_path, euronext_prices(OLD))})
    path = tmp_path / PRICES_FILE
    text = path.read_text(encoding="utf-8")
    assert change[0] in text
    path.write_text(text.replace(*change), encoding="utf-8")
    with pytest.raises(ValidationError, match=match):
        read_price_choices(tmp_path)


def test_thresholds_without_a_monthly_volatility_are_not_touched() -> None:
    with pytest.raises(ValidationError, match="no 'periods_per_year = 12' to change"):
        daily_checks("[risk.volatility]\nenabled = false\n")


# ------------------------------------------------------------------------------ are they enough?
def test_the_distance_from_the_price_paid_by_hand(tmp_path: Path) -> None:
    row, other = _look(tmp_path, BOUGHT, (X, OLD))
    assert row.paid_gap == pytest.approx(100 / 98 - 1, abs=1e-15)
    assert (row.paid_on, row.far_from_paid) == (date(2026, 12, 17), False)
    assert (row.problem, other.problem, other.choice) == ("", "", None)  # Y was never held
    far = _look(tmp_path, [_deposit(1, "2026-12-17"), _trade(2, "2026-12-17", price="120")],
                (X, OLD))[0]  # fmt: skip
    assert far.far_from_paid
    unpriced = _look(tmp_path, [_deposit(1, "2026-12-19"), _trade(2, "2026-12-19")], (X, OLD))[0]
    assert unpriced.paid_gap is None  # a Saturday: nothing to compare


def test_a_fund_held_without_prices(tmp_path: Path) -> None:
    rows = [*BOUGHT, _trade(3, "2026-12-18", isin=Y)]
    held = _look(tmp_path, rows, (X, OLD | NEW))[1]
    assert (held.problem, held.problem_day) == ("none", date(2026, 12, 18))


def test_prices_that_start_late_stop_early_or_have_a_hole(tmp_path: Path) -> None:
    rows = [*BOUGHT, _trade(3, "2026-12-17", isin=Y)]
    full = {f"2026-12-{d}": 100.0 for d in range(14, 32)}
    late = _look(tmp_path, rows, (X, full), (Y, {"2026-12-21": 1.0, "2026-12-31": 1.0}))[1]
    assert (late.problem, late.problem_day) == ("late", date(2026, 12, 17))
    old = _look(tmp_path, rows, (X, full), (Y, OLD))[1]
    assert (old.problem, old.problem_day) == ("old", date(2026, 12, 24))  # 18 + 5 is still good
    hole = _look(tmp_path, rows, (X, full), (Y, OLD | {"2026-12-31": 1.0}))[1]
    assert (hole.problem, hole.left_out) == ("", 7)  # 24 to 30 December, 13 days in all


def test_a_long_hole_and_money_paid_in_during_one(tmp_path: Path) -> None:
    rows = [*BOUGHT, _trade(3, "2026-12-17", isin=Y)]
    days = [f"{d:%Y-%m-%d}" for d in pd.date_range("2026-12-14", "2027-01-05")]
    full = dict.fromkeys(days, 100.0)
    for end, said in (("2027-01-01", ""), ("2027-01-02", "gap")):  # 14 and 15 days after the 18th
        row = _look(
            tmp_path, rows, (X, full), (Y, OLD | dict.fromkeys(days[days.index(end) :], 1.0))
        )[1]
        assert (row.problem, row.left_out) == (said, 0 if said else 8)
    rows.append(_row(4, "2026-12-26", "deposit", amount="100", amount_currency="EUR"))
    row = _look(tmp_path, rows, (X, full), (Y, OLD | {"2026-12-31": 1.0, "2027-01-05": 1.0}))[1]
    assert (row.problem, row.problem_day, row.left_out) == ("flow", date(2026, 12, 26), 2)


def test_a_fund_sold_needs_no_more_prices(tmp_path: Path) -> None:
    full = {f"2026-12-{d}": 100.0 for d in range(14, 32)}
    rows = [
        *BOUGHT, _trade(3, "2026-12-17", isin=Y),
        _row(4, "2026-12-18", "split", isin=Y, quantity="2"),
        _trade(5, "2026-12-21", "sell", isin=Y, units="20"),
    ]  # fmt: skip
    assert _look(tmp_path, rows, (X, full), (Y, OLD))[1].problem == ""
    rows[-1] = _trade(5, "2026-12-21", "sell", isin=Y, units="19")  # one unit is left
    assert _look(tmp_path, rows, (X, full), (Y, OLD))[1].problem == "old"


def test_a_start_after_every_price(tmp_path: Path) -> None:
    """A position dated today with prices of last week: the day it is valued on is named."""
    today = [_row(1, "2026-12-27", "transfer_in", isin=X, quantity="10", price="100",
                  price_currency="EUR")]  # fmt: skip
    row = _look(tmp_path, today, (X, OLD))[0]
    assert (row.problem, row.problem_day) == ("ended", date(2026, 12, 27))
    saturday = [{**today[0], "trade_date": "2026-12-19"}]  # a day after the last price: the same
    row = _look(tmp_path, saturday, (X, OLD))[0]
    assert (row.problem, row.problem_day) == ("ended", date(2026, 12, 19))


def test_the_months_are_those_of_the_analysis(tmp_path: Path) -> None:
    days = pd.bdate_range("2023-11-15", "2026-12-18")
    prices = {f"{d:%Y-%m-%d}": 100.0 for d in days}
    row = _look(tmp_path, [], (X, prices))[0]  # 37 closed months, November 2023 to November 2026
    assert (row.months, row.enough_months) == (36, True)
    short = _look(tmp_path, [], (X, OLD))[0]
    assert (short.days, short.months, short.enough_months) == (3, 0, False)
    broken = {d: p for d, p in prices.items() if d[:7] != "2025-06"}  # a month without a price
    assert _look(tmp_path, [], (X, broken))[0].months == 16  # August 2025 on


def test_a_file_without_its_fund_and_a_table_with_a_mistake(tmp_path: Path) -> None:
    choices = {X: _choose(tmp_path, euronext_prices(OLD))}
    rows = fund_prices(tmp_path, [_row(1, "x", "deposit")], [_fund(Y)], choices, now=_now)
    assert [(r.isin, r.listed, r.days, r.problem) for r in rows] == [(Y, True, 0, ""),
                                                                     (X, False, 3, "")]  # fmt: skip
