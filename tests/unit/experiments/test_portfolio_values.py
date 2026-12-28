"""The days a portfolio is valued on, and two price files of one fund (design note 22.20).

By hand (D), money counted from the start of the day: 100 units at 100 on Friday 18 December 2026
are 10,000. On Sunday 1,000 comes in, so the value is 11,000 over 10,000 + 1,000: 0 %. On Monday the
price is 102: 11,200 / 11,000 - 1 = 1.8182 %. A deposit on Monday morning gives the same.

By hand (note 22.21), 100 units of A at 10 and 50 of B at 20 are 2,000. Seven days later B is at 22
and A has no price: that day is left out. The day after, A is at 11 and B at 21:
2,150 / 2,000 - 1 = 7.5 %. A month: 100 on 30 November, 90 on 27 December, the last price, 99 on
29 January: December is -10 %, January +10 %, together -1 %.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.core.money import Currency
from qrlab.data.errors import DataNotFoundError
from qrlab.experiments.kinds._months import early_ends, monthly_returns
from qrlab.experiments.kinds._portfolio_benchmark import (
    ends_after_holes,
    month_ends,
    months_without_an_end,
)
from qrlab.experiments.kinds._portfolio_values import (
    ValuedPortfolio,
    ValueSettings,
    read_portfolio,
    valuation_dates,
)
from qrlab.experiments.registry import RunContext
from qrlab.instruments import Isin
from qrlab.portfolio import NATIVE_COLUMNS, FlowTiming
from support.price_files import amundi_prices, euronext_prices

ROOT = Path(__file__).parents[3]
FUND = "IE0000000012"
FRIDAY, SUNDAY, MONDAY = date(2026, 12, 18), date(2026, 12, 20), date(2026, 12, 21)
PRICES = {"2026-12-17": 100.0, "2026-12-18": 100.0, "2026-12-21": 102.0}
Row = dict[str, str]


@dataclass
class Files:
    """The inputs of a run, as the kinds receive them."""

    inputs: dict[str, Path]
    groups: dict[str, dict[str, Path]] = field(default_factory=dict)

    def group(self, name: str) -> dict[str, Path]:
        """Return a group's files by key."""
        return self.groups.get(name, {})


def _row(number: int, day: date, kind: str, **cells: str) -> Row:
    fixed = {"id": f"t{number}", "trade_date": day.isoformat(), "kind": kind, "account": "main",
             "fees": "0", "fees_currency": "EUR", "taxes": "0",
             "taxes_currency": "EUR"}  # fmt: skip
    return {**fixed, **cells}


def _deposit(number: int, day: date, amount: str) -> Row:
    return _row(number, day, "deposit", amount=amount, amount_currency="EUR")


def _bought(day: date = date(2026, 12, 17)) -> list[Row]:
    """10,000 paid in and 100 units bought at 100."""
    bought = _row(2, day, "buy", isin=FUND, quantity="100", price="100", price_currency="EUR")
    return [_deposit(1, day, "10000"), bought]


def _mapping(tmp: Path, name: str, layout: str = "euronext_prices", isin: str = FUND) -> Path:
    text = (ROOT / "configs" / "csv_mappings" / f"{layout}.toml").read_text(encoding="utf-8")
    text = text.replace('"LU0000000013"', f'"{isin}"').replace('"IE0000000012"', f'"{isin}"')
    path = tmp / f"{name}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _value(
    tmp: Path, rows: list[Row], *files: tuple[bytes, str] | tuple[bytes, str, str], age: int = 5,
    gap: int | None = None, by_month: bool = False,
) -> ValuedPortfolio:  # fmt: skip
    """Value the rows with price files, each with its layout."""
    lines = [",".join(NATIVE_COLUMNS)]
    lines += [",".join(row.get(c, "") for c in NATIVE_COLUMNS) for row in rows]
    (tmp / "transactions.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tmp / "instruments.toml").write_text(
        f'[{FUND}]\nname = "World"\ninstrument_type = "etf"\nasset_class = "equity"\n'
        'currency = "EUR"\nas_of = 2026-01-01\nsource = "synthetic"\ndomicile = "unknown"\n'
        'replication = "unknown"\ndistribution = "accumulating"\nter = "unknown"\n'
        'benchmark = "unknown"\nhedged_to = "none"\ninception = "unknown"\n'
        'fund_size = "unknown"\n',
        encoding="utf-8",
    )
    paths, mappings = [], []
    for number, (content, layout, *isin) in enumerate(files):
        path = tmp / f"p{number}.xlsx"
        path.write_bytes(content)
        paths.append(path)
        mappings.append(_mapping(tmp, f"m{number}", layout, *isin))
    given = Files(
        {"transactions": tmp / "transactions.csv", "instruments": tmp / "instruments.toml",
         "prices": paths[0], "prices_mapping": mappings[0]},
        {"extra_prices": {f"n{i}": p for i, p in enumerate(paths[1:])},
         "extra_prices_mapping": {f"n{i}": p for i, p in enumerate(mappings[1:])}},
    )  # fmt: skip
    settings = ValueSettings(
        native=True, base=Currency("EUR"), timing=FlowTiming.START_OF_DAY, max_price_age_days=age,
        fx_max_age_days=None, max_price_gap_days=gap,
    )  # fmt: skip
    return read_portfolio(cast(RunContext, cast(Any, given)), settings, by_month=by_month)


EURONEXT = (euronext_prices(PRICES), "euronext_prices")


# ---------------------------------------------------------------------------- the flow days
def test_money_paid_in_on_a_sunday_by_hand(tmp_path: Path) -> None:
    valued = _value(tmp_path, [*_bought(), _deposit(3, SUNDAY, "1000")], EURONEXT)
    assert valued.dates == [date(2026, 12, 17), FRIDAY, SUNDAY, MONDAY]
    assert valued.valuation.totals[SUNDAY] == Decimal(11000)
    assert valued.valuation.totals[MONDAY] == Decimal(11200)
    assert valued.twr.returns.iloc[-2:].tolist() == pytest.approx([0.0, 200 / 11000], abs=1e-15)
    assert (Isin(FUND), SUNDAY, FRIDAY) in valued.valuation.stale_prices  # Friday's price, said


def test_the_same_money_on_monday_morning_gives_the_same_return(tmp_path: Path) -> None:
    sunday = _value(tmp_path, [*_bought(), _deposit(3, SUNDAY, "1000")], EURONEXT)
    monday = _value(tmp_path, [*_bought(), _deposit(3, MONDAY, "1000")], EURONEXT)
    assert monday.dates == [date(2026, 12, 17), FRIDAY, MONDAY]  # no new day
    assert sunday.twr.total == pytest.approx(monday.twr.total, abs=1e-15)


def test_a_flow_day_needs_a_recent_price_too(tmp_path: Path) -> None:
    late = _deposit(3, date(2026, 12, 27), "1000")
    with pytest.raises(DataNotFoundError, match=rf"{FUND}: latest price for 2026-12-27 is from"):
        _value(tmp_path, [*_bought(), late], EURONEXT)
    valued = _value(tmp_path, [*_bought(), late], EURONEXT, age=6)
    assert valued.dates[-1] == date(2026, 12, 27)


def test_the_valuation_dates() -> None:
    days = [date(2026, 12, 16), FRIDAY, MONDAY]
    assert valuation_dates(days, [], first=FRIDAY) == [FRIDAY, MONDAY]
    assert valuation_dates(days, [SUNDAY, MONDAY], first=FRIDAY) == [FRIDAY, SUNDAY, MONDAY]
    with pytest.raises(ValidationError, match="no price dates on or after"):
        valuation_dates(days, [date(2026, 12, 23)], first=date(2026, 12, 23))


# --------------------------------------------------------------------------- the two files
OLD = {"2026-12-17": 100.0, "2026-12-18": 100.0}
NEW = {"2026-12-18": 100.0, "2026-12-21": 102.0}


def test_two_files_of_one_fund_are_joined(tmp_path: Path) -> None:
    one = _value(tmp_path, _bought(), EURONEXT)
    two = _value(tmp_path, _bought(), (euronext_prices(OLD), "euronext_prices"),
                 (euronext_prices(NEW), "euronext_prices"))  # fmt: skip
    assert two.dates == one.dates
    assert two.valuation.totals == one.valuation.totals
    assert one.price_notes == ()
    (note,) = two.price_notes
    assert note.startswith(f"{FUND}: its prices come from 2 files of the same source")
    assert len(two.price_provenance) == 2


def test_files_of_two_sources_are_not_joined(tmp_path: Path) -> None:
    nav = (amundi_prices(NEW, isin=FUND), "amundi_nav")
    with pytest.raises(ValidationError, match="is in 2 price files: they are joined only when"):
        _value(tmp_path, _bought(), EURONEXT, nav)


def test_files_that_differ_name_the_fund(tmp_path: Path) -> None:
    split = (euronext_prices({"2026-12-18": 50.0, "2026-12-21": 51.0}), "euronext_prices")
    with pytest.raises(ValidationError, match=f"{FUND}: the price files differ on 2026-12-18"):
        _value(tmp_path, _bought(), EURONEXT, split)


# ------------------------------------------------------------- holes in the prices (note 22.21)
OTHER = "IE0000000020"
START, SEVENTH, EIGHTH = date(2026, 12, 1), date(2026, 12, 8), date(2026, 12, 9)


def _after(before: str, price: float, prices: dict[str, float]) -> bytes:
    """Write a daily file: 20 weekdays up to ``before`` at one price, then ``prices``."""
    days = pd.bdate_range(end=before, periods=20)
    return euronext_prices({f"{d:%Y-%m-%d}": price for d in days} | prices)


HOLED = (_after("2026-12-01", 10.0, {"2026-12-09": 11.0}), "euronext_prices")
DAILY = (_after("2026-12-01", 20.0, {"2026-12-08": 22.0, "2026-12-09": 21.0}),
         "euronext_prices", OTHER)  # fmt: skip


def _trade(number: int, day: date, kind: str, isin: str, units: str, price: str) -> Row:
    return _row(number, day, kind, isin=isin, quantity=units, price=price, price_currency="EUR")


TWO = [
    _deposit(1, START, "2000"),
    _trade(2, START, "buy", FUND, "100", "10"),
    _trade(3, START, "buy", OTHER, "50", "20"),
]


def test_a_day_in_a_hole_is_left_out_by_hand(tmp_path: Path) -> None:
    valued = _value(tmp_path, TWO, HOLED, DAILY, gap=14)
    assert valued.dates == [START, EIGHTH]
    assert list(valued.valuation.totals.values()) == [Decimal(2000), Decimal(2150)]
    assert valued.twr.total == pytest.approx(0.075, abs=1e-15)
    (note,) = valued.price_notes
    assert note.startswith(f"{FUND}: its latest price was more than 5 days old on 2026-12-08.")

    old = _value(tmp_path, TWO, HOLED, DAILY, age=7)  # the old price accepted: the same total
    assert old.twr.returns.iloc[1:].tolist() == pytest.approx([0.05, 50 / 2100], abs=1e-15)
    assert old.twr.total == pytest.approx(0.075, abs=1e-15)
    assert old.price_notes == ()


def test_a_hole_is_refused_without_the_setting_or_when_it_is_longer(tmp_path: Path) -> None:
    for gap in (None, 7):  # the hole is of 8 days
        with pytest.raises(DataNotFoundError, match=rf"{FUND}: latest price for 2026-12-08 is"):
            _value(tmp_path, TWO, HOLED, DAILY, gap=gap)
    assert _value(tmp_path, TWO, HOLED, DAILY, gap=8).dates == [START, EIGHTH]


def test_money_paid_in_during_a_hole_is_refused(tmp_path: Path) -> None:
    rows = [*TWO, _deposit(4, SEVENTH, "100")]
    with pytest.raises(DataNotFoundError, match=rf"{FUND}: latest price for 2026-12-08 is"):
        _value(tmp_path, rows, HOLED, DAILY, gap=14)


def test_prices_that_end_are_not_a_hole(tmp_path: Path) -> None:
    ended = (_after("2026-12-02", 10.0, {}), "euronext_prices")
    with pytest.raises(DataNotFoundError, match=rf"{FUND}: latest price for 2026-12-08 is"):
        _value(tmp_path, TWO, ended, DAILY, gap=14)


def test_a_fund_sold_inside_its_hole_is_not_needed_any_more(tmp_path: Path) -> None:
    rows = [*TWO, _trade(4, date(2026, 12, 7), "sell", FUND, "100", "10.5")]
    valued = _value(tmp_path, rows, HOLED, DAILY, gap=14)
    assert valued.dates == [START, SEVENTH, EIGHTH]  # 1,050 in cash and 50 units at 22, then at 21
    assert list(valued.valuation.totals.values()) == [Decimal(2000), Decimal(2150), Decimal(2100)]


def test_days_taken_out_of_full_prices_do_not_change_the_total(tmp_path: Path) -> None:
    days = [d.date() for d in pd.bdate_range("2026-01-01", "2026-04-30")]
    walk = [round(100 + 7 * math.sin(n / 3) + n / 10, 4) for n in range(len(days))]
    first = {d.isoformat(): p for d, p in zip(days, walk, strict=True)}
    second = {d.isoformat(): 150 - p for d, p in zip(days, walk, strict=True)}
    rows = [
        _deposit(1, days[0], "10000"),
        _trade(2, days[0], "buy", FUND, "40", str(first[days[0].isoformat()])),
        _trade(3, days[0], "buy", OTHER, "60", str(second[days[0].isoformat()])),
        _deposit(4, date(2026, 3, 2), "1000"),
    ]
    out = {d for d in first if "2026-01-27" < d < "2026-02-06"}
    holed = {d: p for d, p in first.items() if d not in out}
    other = (euronext_prices(second), "euronext_prices", OTHER)
    full = _value(tmp_path, rows, (euronext_prices(first), "euronext_prices"), other)
    less = _value(tmp_path, rows, (euronext_prices(holed), "euronext_prices"), other, gap=14)
    left = sorted(set(full.dates) - set(less.dates))
    assert left == [date(2026, 2, d) for d in (2, 3, 4, 5)]  # 27 January + 5 is still good
    assert less.twr.total == pytest.approx(full.twr.total, abs=1e-14)


# ---------------------------------------------------------------- the months' ends (note 22.21)
ONE = [_deposit(1, date(2026, 11, 30), "100"),
       _trade(2, date(2026, 11, 30), "buy", FUND, "1", "100")]  # fmt: skip


def _december(last: str) -> tuple[bytes, str]:
    return _after("2026-11-30", 100.0, {last: 90.0, "2027-01-29": 99.0}), "euronext_prices"


def test_a_month_closed_at_its_last_price_by_hand(tmp_path: Path) -> None:
    valued = _value(tmp_path, ONE, _december("2026-12-27"), by_month=True)
    close = date(2026, 12, 31)
    assert valued.dates == [date(2026, 11, 30), date(2026, 12, 27), close, date(2027, 1, 29)]
    assert valued.valuation.totals[close] == Decimal(90)
    returns = valued.twr.returns
    assert math.prod(1.0 + returns.to_numpy()[:-1]) - 1.0 == pytest.approx(-0.10, abs=1e-15)
    assert returns.iloc[-1] == pytest.approx(0.10, abs=1e-15)
    assert valued.twr.total == pytest.approx(-0.01, abs=1e-15)
    (note,) = valued.price_notes
    assert "valued at the latest prices on 2026-12-31" in note


def test_a_month_is_closed_only_when_asked_and_with_a_recent_price(tmp_path: Path) -> None:
    days = [date(2026, 11, 30), date(2026, 12, 27), date(2027, 1, 29)]
    assert _value(tmp_path, ONE, _december("2026-12-27")).dates == days
    near = _value(tmp_path, ONE, _december("2026-12-28"), by_month=True)
    assert near.dates[1:-1] == [date(2026, 12, 28)]  # three days: the month is closed already
    old = _value(tmp_path, ONE, _december("2026-12-25"), by_month=True)
    assert old.dates[1:-1] == [date(2026, 12, 25)]  # six days: too old
    assert old.price_notes == ()


def test_the_months_after_the_last_hole() -> None:
    days = [date(2026, m, d) for m, d in ((1, 30), (2, 20), (3, 31), (4, 24), (5, 29), (6, 30))]
    assert [str(m) for m in months_without_an_end(days)] == ["2026-02", "2026-04"]
    ends, hole = ends_after_holes(days)
    assert (list(ends.values()), str(hole)) == ([date(2026, 5, 29), date(2026, 6, 30)], "2026-04")
    whole = [date(2026, 1, 10), date(2026, 2, 27), date(2026, 3, 31), date(2026, 4, 10)]
    assert ends_after_holes(whole) == (month_ends(whole), None)  # incomplete ones are no holes
    assert months_without_an_end(whole) == []


def test_the_months_of_a_price() -> None:
    """December ends 4 days after its last price; the last month's file just stops."""
    days = ["2026-11-30", "2026-12-27", "2027-01-29", "2027-02-24"]
    level = pd.Series([100.0, 90.0, 99.0, 99.0], index=pd.DatetimeIndex(days))
    found = monthly_returns(level, max_age_days=5)
    assert found.index.tolist() == list(pd.to_datetime(["2026-12-31", "2027-01-31"]))
    assert found.tolist() == pytest.approx([-0.10, 0.10], abs=1e-15)
    assert early_ends(level, max_age_days=5).tolist() == [pd.Timestamp("2026-12-31")]
    strict = monthly_returns(level, max_age_days=3)
    assert strict.isna().tolist() == [True, True]
    assert len(early_ends(level, max_age_days=3)) == 0
    assert len(monthly_returns(level.iloc[:0], max_age_days=5)) == 0
