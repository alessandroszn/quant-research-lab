"""The days a portfolio is valued on, and two price files of one fund (design note 22.20).

By hand (D), money counted from the start of the day: 100 units at 100 on Friday 18 December 2026
are 10,000. On Sunday 1,000 comes in, so the value is 11,000 over 10,000 + 1,000: 0 %. On Monday the
price is 102: 11,200 / 11,000 - 1 = 1.8182 %. A deposit on Monday morning gives the same.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pytest

from qrlab.core.errors import ValidationError
from qrlab.core.money import Currency
from qrlab.data.errors import DataNotFoundError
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


def _value(tmp: Path, rows: list[Row], *files: tuple[bytes, str], age: int = 5) -> ValuedPortfolio:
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
    for number, (content, layout) in enumerate(files):
        path = tmp / f"p{number}.xlsx"
        path.write_bytes(content)
        paths.append(path)
        mappings.append(_mapping(tmp, f"m{number}", layout))
    given = Files(
        {"transactions": tmp / "transactions.csv", "instruments": tmp / "instruments.toml",
         "prices": paths[0], "prices_mapping": mappings[0]},
        {"extra_prices": {f"n{i}": p for i, p in enumerate(paths[1:])},
         "extra_prices_mapping": {f"n{i}": p for i, p in enumerate(mappings[1:])}},
    )  # fmt: skip
    settings = ValueSettings(
        native=True, base=Currency("EUR"), timing=FlowTiming.START_OF_DAY, max_price_age_days=age,
        fx_max_age_days=None,
    )  # fmt: skip
    return read_portfolio(cast(RunContext, cast(Any, given)), settings)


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
