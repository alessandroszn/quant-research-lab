"""Write the invented portfolio of the ``explain_portfolio`` example (design note 22.19b).

Usage, from the repository root: ``uv run python scripts/make_example_portfolio.py``

Nothing here is real: three funds with made-up ISINs, priced twice a month from the synthetic
blocks of ``scripts/make_example_blocks.py`` minus a yearly cost and plus seeded noise, and six
years of made-up transactions on them. It holds world shares and euro government bonds from
January 2016 and pays in every month; from 2019 it also buys US shares in dollars; in March 2020
it sells part of the world shares, and it buys them back in September. A test checks that the
committed files equal this script's output.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from qrlab.blocks import block_returns
from qrlab.core.calendar import target2_calendar
from qrlab.core.money import Currency, Money
from qrlab.experiments.kinds._blocks import load
from qrlab.instruments.identifiers import Isin
from qrlab.portfolio import Transaction, TransactionKind, write_native_csv

__all__ = ["FILES", "OUTPUT", "files", "main"]

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ROOT / "examples" / "data" / "blocks"
OUTPUT = ROOT / "examples" / "data" / "explained_portfolio"
FILES = (
    "transactions.csv", "prices.csv", "prices_mapping.toml", "prices_usd.csv",
    "prices_usd_mapping.toml", "instruments.toml", "blocks.toml",
)  # fmt: skip
_SOURCES = {
    "Developed_3_Factors": "Developed_3_Factors_CSV.zip",
    "F-F_Research_Data_Factors": "F-F_Research_Data_Factors_CSV.zip",
    "eurofxref-hist": "eurofxref-hist.zip",
    "yc_aaa_spot_9y": "yc_aaa_spot_9y.csv",
    "yc_aaa_spot_10y": "yc_aaa_spot_10y.csv",
}
_SEED = 20261226
WORLD, BONDS, US = "IE0000000012", "IE0000000020", "US0000001000"  # made-up, valid check digits
_FUNDS = {  # ISIN -> (block, currency, yearly cost)
    WORLD: ("developed_equity", "EUR", 0.0020),
    BONDS: ("euro_gov_10y", "EUR", 0.0015),
    US: ("us_equity", "USD", 0.0010),
}
_FEE = Decimal("3.00")
_EUR, _USD = Currency("EUR"), Currency("USD")

_MAPPING = """# Invented prices of an invented portfolio (design note 22.19b), in {currency}.
file_format = "csv"
skip_rows = 0
value_affixes = []
missing_tokens = []
date_column = "Date"
date_format = "%Y-%m-%d"
delimiter = ","
decimal_separator = "."
thousands_separator = ""
encoding = "utf-8"
currency = "{currency}"
frequency = "daily"
"""
_COLUMN = """
[columns."{isin}"]
instrument = "{isin}"
price_type = "price"
"""
_INSTRUMENT = """
[{isin}]
name = "{name}"
instrument_type = "etf"
asset_class = "{asset_class}"
currency = "{currency}"
as_of = 2021-12-31
domicile = "IE"
replication = "physical_sampling"
distribution = "accumulating"
ter = "{ter:.4f}"
benchmark = "{benchmark}"
hedged_to = "none"
inception = "unknown"
fund_size = "unknown"
source = "synthetic example"
"""
_BLOCKS = f"""# Each invented fund, and the cash, said in building blocks.
[{WORLD}]
developed_equity = 1.0

[{BONDS}]
euro_gov_10y = 1.0

[{US}]
us_equity = 1.0

[cash]
EUR = {{ euro_cash = 1.0 }}
USD = {{ euro_cash = 1.0 }}
"""


def _dates() -> pd.DatetimeIndex:
    """Return two days a month: the first TARGET2 day from the 15th on, and the last."""
    calendar = target2_calendar(range(2014, 2023))
    out = []
    for month in pd.period_range("2015-01", "2021-12", freq="M"):
        days = calendar.business_days(month.start_time.date(), month.end_time.date())
        out += [next(d for d in days if d.day >= 15), days[-1]]
    return pd.DatetimeIndex(out)


def _prices(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Return each fund's price: every month's return is its block's, less its cost and noise."""
    data = {name: load(BLOCKS / file, name) for name, file in _SOURCES.items()}
    rng = np.random.default_rng(_SEED)
    out = {}
    for isin, (name, currency, cost) in _FUNDS.items():
        found = block_returns([name], data, currency=currency, real=False).returns[name]
        found = found.loc["2015-01":"2021-12"]
        monthly = found.to_numpy() - cost / 12 + rng.normal(0.0, 0.0005, len(found))
        half = rng.normal(0.5, 0.3, len(found))  # how much of the month the first half does
        level, prices = 100.0, []
        for total, share in zip(monthly, half, strict=True):
            prices += [level * (1.0 + share * total), level * (1.0 + total)]
            level *= 1.0 + total
        out[isin] = prices
    return pd.DataFrame(out, index=dates).round(4)


class _Book:
    """Writes the transactions one by one, keeping the units held."""

    def __init__(self, prices: pd.DataFrame, rates: pd.Series) -> None:
        self.prices, self.rates = prices, rates
        self.units = dict.fromkeys(_FUNDS, Decimal(0))
        self.rows: list[Transaction] = []

    def _add(
        self,
        day: pd.Timestamp,
        kind: TransactionKind,
        *,
        isin: str | None = None,
        quantity: Decimal | None = None,
        price: Money | None = None,
        amount: Money | None = None,
        fees: Money | None = None,
        taxes: Money | None = None,
        fx_counter: Money | None = None,
        note: str = "",
    ) -> None:
        nothing = Money(Decimal(0), _EUR)
        self.rows.append(
            Transaction(
                id=f"t{len(self.rows) + 1}", trade_date=day.date(), kind=kind, account="main",
                isin=None if isin is None else Isin(isin), quantity=quantity, price=price,
                amount=amount, fees=fees or nothing, taxes=taxes or nothing,
                fx_counter=fx_counter, note=note,
            )
        )  # fmt: skip

    def deposit(self, day: pd.Timestamp, amount: int) -> None:
        self._add(day, TransactionKind.DEPOSIT, amount=Money(Decimal(amount), _EUR))

    def _price(self, day: pd.Timestamp, isin: str) -> Decimal:
        return Decimal(f"{float(self.prices[isin][day]):.4f}")

    def buy(self, day: pd.Timestamp, isin: str, amount: Decimal) -> None:
        """Spend at most ``amount`` euros, the fee included; dollars are bought first."""
        currency, spend = _EUR, amount - _FEE
        if isin == US:
            rate = Decimal(f"{self.rates[day]:.4f}")
            dollars = (spend * rate * Decimal("0.999")).quantize(Decimal("0.01"))
            self._add(
                day, TransactionKind.FX_CONVERSION, amount=Money(spend, _EUR),
                fx_counter=Money(dollars, _USD),
            )  # fmt: skip
            currency, spend = _USD, dollars
        price = self._price(day, isin)
        units = (spend / price).quantize(Decimal("0.001"), rounding="ROUND_DOWN")
        self.units[isin] += units
        self._add(
            day, TransactionKind.BUY, isin=isin, quantity=units, price=Money(price, currency),
            fees=Money(_FEE, _EUR),
        )  # fmt: skip

    def sell(self, day: pd.Timestamp, isin: str, share: str, tax: str = "0") -> Decimal:
        """Sell a share of the units; return the euros it leaves."""
        price = self._price(day, isin)
        units = (self.units[isin] * Decimal(share)).quantize(Decimal("0.001"))
        self.units[isin] -= units
        self._add(
            day, TransactionKind.SELL, isin=isin, quantity=units, price=Money(price, _EUR),
            fees=Money(_FEE, _EUR), taxes=Money(Decimal(tax), _EUR),
        )  # fmt: skip
        left = units * price - _FEE - Decimal(tax)
        return left.quantize(Decimal("0.01"), rounding="ROUND_DOWN")

    def custody(self, day: pd.Timestamp) -> None:
        self._add(
            day, TransactionKind.FEE, amount=Money(Decimal(12), _EUR), note="yearly custody fee"
        )


def _transactions(prices: pd.DataFrame, rates: pd.Series) -> list[Transaction]:
    book = _Book(prices, rates)
    middles = prices.index[::2][12:]  # from January 2016
    for day in middles:
        if day == middles[0]:
            book.deposit(day, 10_100)
            book.buy(day, WORLD, Decimal(6000))
            book.buy(day, BONDS, Decimal(4000))
            continue
        book.deposit(day, 300)
        other = US if day.year >= 2019 else WORLD
        book.buy(day, other, Decimal(200))
        book.buy(day, BONDS, Decimal(100))
        if (day.year, day.month) == (2020, 3):
            book.buy(day, BONDS, book.sell(day, WORLD, "0.4", tax="150"))
        if (day.year, day.month) == (2020, 9):
            book.buy(day, WORLD, book.sell(day, BONDS, "0.4"))
        if day.month == 12:
            book.custody(day)
    return book.rows


def _csv(prices: pd.DataFrame) -> bytes:
    lines = [",".join(["Date", *map(str, prices.columns)])]
    lines += [
        ",".join([f"{day:%Y-%m-%d}", *(f"{v:.4f}" for v in row)])
        for day, row in zip(prices.index, prices.to_numpy(), strict=True)
    ]
    return ("\n".join(lines) + "\n").encode()


def _toml(currency: str, isins: Sequence[str]) -> bytes:
    columns = "".join(_COLUMN.format(isin=isin) for isin in isins)
    return (_MAPPING.format(currency=currency) + columns).encode()


def files() -> dict[str, bytes]:
    """Return every example file's name and bytes."""
    dates = _dates()
    prices = _prices(dates)
    rates = load(BLOCKS / _SOURCES["eurofxref-hist"], "eurofxref-hist").data["USD"]
    transactions = _transactions(prices, rates.reindex(dates))
    assert min(t.trade_date for t in transactions) == date(2016, 1, 15)
    instruments = "# Synthetic master data of invented funds (made-up ISINs)." + "".join(
        _INSTRUMENT.format(
            isin=isin, name=name, asset_class=asset_class, currency=_FUNDS[isin][1],
            ter=_FUNDS[isin][2], benchmark=benchmark,
        )
        for isin, name, asset_class, benchmark in (
            (WORLD, "Invented World Equity UCITS ETF", "equity", "Invented World Index"),
            (BONDS, "Invented Euro Government Bond UCITS ETF", "fixed_income",
             "Invented Euro Government 10 Year Index"),
            (US, "Invented US Equity UCITS ETF", "equity", "Invented US Index"),
        )
    )  # fmt: skip
    return {
        "transactions.csv": write_native_csv(transactions),
        "prices.csv": _csv(prices[[WORLD, BONDS]]),
        "prices_mapping.toml": _toml("EUR", [WORLD, BONDS]),
        "prices_usd.csv": _csv(prices[[US]]),
        "prices_usd_mapping.toml": _toml("USD", [US]),
        "instruments.toml": instruments.encode(),
        "blocks.toml": _BLOCKS.encode(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Write the files; return 0, or 2 when called with arguments."""
    if sys.argv[1:] if argv is None else argv:
        print(__doc__)
        return 2
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, content in files().items():
        (OUTPUT / name).write_bytes(content)
        print(f"written {(OUTPUT / name).relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
