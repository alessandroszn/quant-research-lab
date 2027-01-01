"""Cash accounts, the foreign credit and the monthly rates (design note 20.1), by hand.

Cash in Italy, €34.20 a year (circolare 48/E of 2012, its own examples):

- example 4, quarterly averages of 4,000, 4,000, 4,000 and 60,000: 0, 0, 0 and 8.55;
- example 5, one bank: A yearly, 53,000 in the first quarter and 1,000 after, an average of
  (53,000 x 90 + 1,000 x 275) / 365 = 13,821.92; B quarterly, 2,000 all year. A pays 34.20, B
  8.55 in the first quarter only: 42.75;
- example 6, averages of -3,000 and 6,000: only the second pays, 34.20;
- 10,000 for 90 days and 2,000 for 275: (900,000 + 550,000) / 365 = 3,972.60 on yearly
  statements, nothing due; on quarterly ones the first quarter pays 8.55.

Cash abroad (instructions Redditi PF 2026, quadro RW, the two examples of column 29):

- 1,000 whole and 7,000 at 50 %: 1,000 + 3,500 = 4,500, nothing due;
- 5,000 at 50 % and 3,000 whole: 2,500 + 3,000 = 5,500: 34.20 x 50 % = 17.10, and 34.20.

Credit: 100 units at 100 all year abroad are an IVAFE of 0.002 x 10,000 = 20.00.
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pytest

from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.data.errors import DataNotFoundError
from qrlab.data.provenance import Dataset
from qrlab.portfolio.ledger import ToBase, replay
from qrlab.portfolio.transactions import Transaction, TransactionKind
from qrlab.portfolio.valuation import EcbConverter, PriceSeries
from qrlab.tax.italy_wealth import (
    CashAccount,
    Custody,
    Statements,
    WealthTaxes,
    Where,
    parse_custody,
    wealth_taxes,
)
from support.portfolio import EUR, USD, X, eur_only, money, price_series, synthetic_fx, tx

K = TransactionKind
START = date(2024, 12, 31)  # the accounts exist before 2025, so 2025 is whole
YEAR, QUARTER, MONTH = Statements.YEAR, Statements.QUARTER, Statements.MONTH


def _italy(statements: Statements, bank: str = "B") -> Custody:
    return Custody(Where.ITALY, YEAR, None, CashAccount(bank, statements))


def _abroad(share: str = "1", bank: str = "B") -> Custody:
    return Custody(Where.ABROAD, None, Decimal(share), CashAccount(bank, None))


def _move(day: date, amount: int, account: str = "main", currency: str = "EUR") -> Transaction:
    kind = K.DEPOSIT if amount > 0 else K.WITHDRAWAL
    return tx(f"{account}{day}{amount}", day, kind, amount=money(abs(amount), currency),
              account=account)  # fmt: skip


def _run(
    transactions: list[Transaction],
    custody: dict[str, Custody],
    *,
    to_base: ToBase = eur_only,
    as_of: date = date(2025, 12, 31),
    prices: dict[date, float] | None = None,
    series: PriceSeries | None = None,
) -> WealthTaxes:
    history = replay(transactions, base=EUR, to_base=to_base, allow_negative_cash=True)
    if prices is not None:
        series = price_series(prices)
    return wealth_taxes(
        history=history,
        transactions=transactions,
        custody=custody,
        prices={} if series is None else {X: series},
        to_base=to_base,
        max_price_age_days=0,
        as_of=as_of,
    )


def _paid(result: WealthTaxes, account: str = "main", year: int = 2025) -> list[str]:
    return [
        str(i.amount)
        for i in result.items
        if i.account == account and i.year == year and i.tax.endswith("_cash")
    ]


# --------------------------------------------------------------------------- cash in Italy
def test_circular_example_4_quarterly() -> None:
    txs = [_move(START, 4000), _move(date(2025, 10, 1), 56000)]
    result = _run(txs, {"main": _italy(QUARTER)})
    assert _paid(result) == ["0", "0", "0", "8.55"]
    assert [i.value for i in result.items if i.year == 2025] == [4000, 4000, 4000, 60000]
    assert result.years[-1].stamp_duty_cash == Decimal("8.55")
    assert result.years[-1].stamp_duty == 0  # the securities' duty stays apart
    assert result.cash_accounts == ("main",)


def test_circular_example_5_two_accounts_in_one_bank() -> None:
    txs = [_move(START, 53000, "A"), _move(START, 2000, "B"), _move(date(2025, 4, 1), -52000, "A")]
    result = _run(txs, {"A": _italy(YEAR), "B": _italy(QUARTER)})
    assert _paid(result, "A") == ["34.20"]
    assert _paid(result, "B") == ["8.55", "0", "0", "0"]
    assert result.years[-1].stamp_duty_cash == Decimal("42.75")
    (yearly,) = [i for i in result.items if i.account == "A" and i.year == 2025]
    assert yearly.value.quantize(Decimal("0.01")) == Decimal("13821.92")
    # In two different banks B's 2,000 stay under the limit alone.
    apart = _run(txs, {"A": _italy(YEAR), "B": _italy(QUARTER, "C")})
    assert _paid(apart, "B") == ["0", "0", "0", "0"]


def test_circular_example_6_a_negative_average_neither_pays_nor_counts() -> None:
    txs = [_move(START, -3000, "A"), _move(START, 6000, "B")]
    result = _run(txs, {"A": _italy(YEAR), "B": _italy(YEAR)})
    assert _paid(result, "A") == ["0"]
    assert _paid(result, "B") == ["34.20"]  # 6,000, not 3,000


def test_the_statement_period_matters() -> None:
    txs = [_move(START, 10000), _move(date(2025, 4, 1), -8000)]
    yearly = _run(txs, {"main": _italy(YEAR)})
    assert _paid(yearly) == ["0"]
    assert yearly.items[-1].value.quantize(Decimal("0.01")) == Decimal("3972.60")
    assert _paid(_run(txs, {"main": _italy(QUARTER)})) == ["8.55", "0", "0", "0"]
    assert _paid(_run(txs, {"main": _italy(MONTH)})) == ["2.85"] * 3 + ["0"] * 9


def test_the_limit_is_included_in_the_exemption() -> None:
    assert _paid(_run([_move(START, 5000)], {"main": _italy(YEAR)})) == ["0"]
    above = [_move(START, 5000), tx("c", START, K.DEPOSIT, amount=money("0.01"))]
    assert _paid(_run(above, {"main": _italy(YEAR)})) == ["34.20"]


def test_an_account_opened_during_the_year() -> None:
    # Example 3's account B: from 20 November, 42 days: 34.20 x 42/365 = 3.9353 -> 3.94.
    opened = [_move(date(2025, 11, 20), 25000)]
    result = _run(opened, {"main": _italy(QUARTER)})
    assert _paid(result) == ["3.94"]
    assert (result.items[0].days, result.items[0].value) == (42, Decimal(25000))
    # One day costs 34.20 / 365 = 0.09, so the minimum of 1 euro applies.
    assert _paid(_run([_move(date(2025, 12, 31), 25000)], {"main": _italy(YEAR)})) == ["1"]
    # A leap year divides by 366: 34.20 x 184/366 = 17.19 (the circular's own figure).
    leap = _run([_move(date(2024, 7, 1), 25000)], {"main": _italy(YEAR)}, as_of=START)
    assert _paid(leap, year=2024) == ["17.19"]


# ---------------------------------------------------------------------------- cash abroad
@pytest.mark.parametrize(
    ("first", "second", "paid"),
    [
        ((1000, "1"), (7000, "0.5"), (["0"], ["0"])),
        ((5000, "0.5"), (3000, "1"), (["17.10"], ["34.20"])),
    ],
)
def test_the_two_examples_of_the_instructions(
    first: tuple[int, str], second: tuple[int, str], paid: tuple[list[str], list[str]]
) -> None:
    txs = [_move(START, first[0], "A"), _move(START, second[0], "B")]
    result = _run(txs, {"A": _abroad(first[1]), "B": _abroad(second[1])})
    assert (_paid(result, "A"), _paid(result, "B")) == paid
    total = sum(Decimal(p) for p in (*paid[0], *paid[1]))
    last = result.years[-1]
    assert (last.ivafe, last.ivafe_cash, last.ivafe_net, last.ivafe_payable) == (
        Decimal(0), total, total, total,
    )  # fmt: skip


def test_abroad_has_no_minimum_and_counts_the_days() -> None:
    # 12 days from 20 December: 34.20 x 12/365 = 1.12; one day: 0.09.
    assert _paid(_run([_move(date(2025, 12, 20), 9000)], {"main": _abroad()})) == ["1.12"]
    assert _paid(_run([_move(date(2025, 12, 31), 9000)], {"main": _abroad()})) == ["0.09"]


def test_the_same_bank_name_in_italy_and_abroad_is_not_summed() -> None:
    txs = [_move(START, 3000, "A"), _move(START, 3000, "B")]
    result = _run(txs, {"A": _italy(YEAR), "B": _abroad()})
    assert (_paid(result, "A"), _paid(result, "B")) == (["0"], ["0"])


# ------------------------------------------------------------------------------ the credit
@pytest.mark.parametrize(
    ("paid", "credit", "net", "payable"),
    [("25", "20", "0", "0"), ("5", "5", "15", "15"), ("9", "9", "11", "0"), ("8", "8", "12", "0")],
)
def test_the_foreign_credit(paid: str, credit: str, net: str, payable: str) -> None:
    txs = [
        _move(START, 10000),
        tx("b", START, K.BUY, isin=X, quantity="100", price=money(100)),
    ]
    spec = Custody(Where.ABROAD, None, Decimal(1), None, ((2025, Decimal(paid)),))
    prices = {START: 100.0, date(2025, 12, 31): 100.0}
    last = _run(txs, {"main": spec}, prices=prices).years[-1]
    assert last.ivafe == 20
    assert (last.credit, last.ivafe_net) == (Decimal(credit), Decimal(net))
    assert last.ivafe_payable == Decimal(payable)


def test_the_credit_stays_on_its_account_and_year() -> None:
    txs = [_move(START, 9000, "A"), _move(START, 9000, "B")]
    custody = {
        "A": Custody(Where.ABROAD, None, Decimal(1), CashAccount("B", None),
                     ((2024, Decimal(3)), (2025, Decimal(50)))),
        "B": _abroad(),
    }  # fmt: skip
    first, last = _run(txs, custody).years
    assert (first.credit, first.ivafe_net) == (Decimal("0.09"), Decimal("0.09"))  # one day each
    assert (last.credit, last.ivafe_net) == (Decimal("34.20"), Decimal("34.20"))  # B still pays


# --------------------------------------------------------------------------- exchange rates
def _fx(rates: dict[date, float]) -> Dataset:
    return synthetic_fx({d: {"USD": r} for d, r in rates.items()})


def test_the_monthly_average_rate() -> None:
    rates = {date(2025, 11, 28): 9.0, date(2025, 12, 1): 1.10, date(2025, 12, 31): 1.20,
             date(2026, 1, 2): 9.0}  # fmt: skip
    convert = EcbConverter(_fx(rates), base=EUR, max_age_days=0)
    assert convert.at_monthly_average(money(1150, "USD"), date(2025, 12, 9)) == money(1000)
    assert convert.at_monthly_average(money(7), date(2025, 12, 9)) == money(7)
    in_usd = EcbConverter(_fx(rates), base=USD, max_age_days=0)
    assert in_usd.at_monthly_average(money(1000), date(2025, 12, 9)) == money(1150, "USD")
    assert convert.stale_uses == ()
    with pytest.raises(DataNotFoundError, match="GBP"):
        convert.at_monthly_average(money(1, "GBP"), date(2025, 12, 9))


@pytest.mark.parametrize(
    "rates",
    [
        {date(2025, 11, 28): 1.1},  # no rate in the month
        {date(2025, 12, 1): 1.1, date(2025, 12, 19): 1.2},  # the file stops before its end
        {date(2025, 12, 12): 1.1, date(2025, 12, 31): 1.2},  # it starts after its beginning
        {date(2025, 12, 1): 1.1, date(2025, 12, 9): np.nan, date(2025, 12, 31): 1.2},  # a hole
    ],
)
def test_an_incomplete_month_has_no_average(rates: dict[date, float]) -> None:
    convert = EcbConverter(_fx(rates), base=EUR, max_age_days=3)
    with pytest.raises(DataNotFoundError, match="average of 2025-12"):
        convert.at_monthly_average(money(1, "USD"), date(2025, 12, 31))


def test_the_ivafe_uses_the_monthly_average_and_the_stamp_duty_the_day() -> None:
    # 115 units at $100 on 31 December: 11,500 / 1.15 = 10,000 at the average, IVAFE 20.00;
    # 11,500 / 1.20 = 9,583.33 at the day's rate, stamp duty 19.17 -> 19.20.
    days = {START: 1.0, date(2025, 12, 1): 1.10, date(2025, 12, 31): 1.20}
    convert = EcbConverter(_fx(days), base=EUR, max_age_days=0)
    txs = [
        _move(START, 11500, currency="USD"),
        tx("b", START, K.BUY, isin=X, quantity="115", price=money(100, "USD")),
    ]
    series = price_series({START: 100.0, date(2025, 12, 31): 100.0}, currency=USD)
    abroad = Custody(Where.ABROAD, None, Decimal(1))
    in_2025 = Custody(Where.ITALY, YEAR, None)

    # 2024 needs its December average too, so the file must cover that month.
    full = {date(2024, 12, 2): 1.0} | days
    covered = EcbConverter(_fx(full), base=EUR, max_age_days=3)
    last = _run(txs, {"main": abroad}, to_base=covered, series=series).years[-1]
    assert last.ivafe == Decimal("20.00")
    duty = _run(txs, {"main": in_2025}, to_base=convert, series=series).years[-1]
    assert duty.stamp_duty == Decimal("19.20")


def test_foreign_cash_is_converted_day_by_day_without_filling_the_warnings() -> None:
    # $6,600 at 1.10 until 30 June (181 days) and at 1.65 after (184): 6,000 and 4,000 euro.
    days = [START + timedelta(days=n) for n in range(366)]
    rates = {d: 1.10 if d <= date(2025, 6, 30) else 1.65 for d in days if d.weekday() < 5}
    convert = EcbConverter(_fx(rates), base=EUR, max_age_days=3)
    result = _run([_move(START, 6600, currency="USD")], {"main": _italy(YEAR)}, to_base=convert)
    expected = (Decimal(6000) * 181 + Decimal(4000) * 184) / 365  # 4,991.78: exempt
    assert abs(result.items[-1].value - expected) < Decimal("1e-15")
    assert _paid(result) == ["0"]
    assert convert.stale_uses == ()  # weekends are not listed one by one in the report
    short = EcbConverter(_fx(rates), base=EUR, max_age_days=1)
    with pytest.raises(ValidationError, match=r"'main' on 2025-01-05.*fx_max_age_days"):
        _run([_move(START, 6600, currency="USD")], {"main": _italy(YEAR)}, to_base=short)


# --------------------------------------------------------------------------------- errors
def test_parse_cash_and_credit() -> None:
    parsed = parse_custody({
        "Bank": {"where": "italy", "statements": "year",
                 "cash": {"statements": "quarter", "bank": " Bank A "}},
        "Broker": {"where": "abroad", "share": 0.5, "cash": {"bank": "Broker B"},
                   "foreign_wealth_tax": {"2025": 12.3, "2024": 0}},
    })  # fmt: skip
    assert parsed["Bank"].cash == CashAccount("Bank A", QUARTER)
    assert parsed["Broker"].cash == CashAccount("Broker B", None)
    assert parsed["Broker"].foreign_wealth_tax == ((2024, Decimal(0)), (2025, Decimal("12.3")))
    italy: dict[str, object] = {"where": "italy", "statements": "year"}
    abroad: dict[str, object] = {"where": "abroad", "share": 1}
    bad: list[tuple[dict[str, object], str]] = [
        (italy | {"cash": 1}, r"'A'\] cash must be a table"),
        (italy | {"cash": {"bank": "B"}}, r"cash.*missing \['statements'\]"),
        (italy | {"cash": {"bank": " ", "statements": "year"}}, "bank must be a name"),
        (italy | {"cash": {"bank": "B", "statements": "week"}}, "statements must be one of"),
        (abroad | {"cash": {"bank": "B", "statements": "year"}}, r"refused \['statements'\]"),
        (italy | {"foreign_wealth_tax": {"2025": 1}}, r"refused \['foreign_wealth_tax'\]"),
        (abroad | {"foreign_wealth_tax": 3}, "foreign_wealth_tax must be a table"),
        (abroad | {"foreign_wealth_tax": {"last": 3}}, "year from 2014 to 2027, got 'last'"),
        (abroad | {"foreign_wealth_tax": {"2028": 3}}, "year from 2014 to 2027, got '2028'"),
        (abroad | {"foreign_wealth_tax": {"2025": -1}}, "2025 must be an amount of 0 or more"),
        (abroad | {"foreign_wealth_tax": {"2025": True}}, "2025 must be an amount of 0 or more"),
        (abroad | {"foreign_wealth_tax": {"2025": float("inf")}}, "must be an amount of 0 or"),
    ]
    for spec, message in bad:
        with pytest.raises(ValidationError, match=message):
            parse_custody({"A": spec})


def test_a_declared_account_must_exist_and_the_base_be_the_euro() -> None:
    txs = [_move(START, 9000)]
    with pytest.raises(ValidationError, match=r"no transactions: \['mian'\]"):
        _run(txs, {"mian": _italy(YEAR)})
    credit = Custody(Where.ABROAD, None, Decimal(1), None, ((2025, Decimal(1)),))
    with pytest.raises(ValidationError, match=r"no transactions: \['mian'\]"):
        _run(txs, {"main": _abroad(), "mian": credit})
    dollars = [_move(START, 9000, currency="USD")]

    def same(amount: Money, on: date) -> Money:
        return amount

    history = replay(dollars, base=USD, to_base=same)
    with pytest.raises(ValidationError, match="base currency EUR"):
        wealth_taxes(history=history, transactions=dollars, custody={"main": _abroad()}, prices={},
                     to_base=same, max_price_age_days=0, as_of=date(2025, 12, 31))  # fmt: skip


def test_without_cash_nothing_is_computed_on_it() -> None:
    txs = [_move(START, 90000), tx("b", START, K.BUY, isin=X, quantity="1", price=money(100))]
    prices = {START: 100.0, date(2025, 12, 31): 100.0}
    result = _run(txs, {"main": Custody(Where.ITALY, YEAR, None)}, prices=prices)
    assert result.cash_accounts == ()
    assert {i.tax for i in result.items} == {"stamp_duty"}
    assert result.years[-1].stamp_duty_cash == 0
