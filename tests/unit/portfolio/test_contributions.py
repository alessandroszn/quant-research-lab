"""What each holding added to a portfolio's return (design note 22.19b).

The hand month: 1,000 EUR, 800 in a fund and 200 in cash. Half-way the fund is up 2 %, and 100
EUR more go into it with a fee of 1 EUR; then it gains 1.5 %. At the end 929.74 + 99 = 1,028.74.
The fund's contribution is 16/1,000 + 13.74/1,000 = 2.974 %, the fee's -0.1 %, the return 2.874 %.
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.portfolio import (
    Contributions,
    FlowTiming,
    LedgerHistory,
    PriceSeries,
    Transaction,
    TransactionKind,
    Valuation,
    contribution_by_position,
    external_flows_by_date,
    holding_returns,
    monthly_contributions,
    pnl_breakdown,
    replay,
    time_weighted_returns,
    value_portfolio,
)
from qrlab.portfolio.contributions import COSTS, period_contributions
from support.portfolio import EUR, USD, FixedRates, X, Y, eur_only, money, price_series, tx

K = TransactionKind
A, M, B = date(2026, 1, 30), date(2026, 2, 13), date(2026, 2, 27)
START = [
    tx("d", A, K.DEPOSIT, amount=money(1000)),
    tx("b", A, K.BUY, isin=X, quantity="8", price=money(100)),
]
RISE = {A: 100.0, M: 102.0, B: 103.53}  # 1.02 x 1.015


def _run(
    transactions: list[Transaction],
    prices: dict[date, float],
    timing: FlowTiming = FlowTiming.START_OF_DAY,
) -> tuple[Contributions, LedgerHistory, Valuation]:
    history = replay(transactions, base=EUR, to_base=eur_only)
    valuation = value_portfolio(
        history, {X: price_series(prices)}, eur_only, dates=list(prices), max_price_age_days=0
    )
    return (
        period_contributions(history, valuation, eur_only, flow_timing=timing),
        history,
        valuation,
    )


def _month(transactions: list[Transaction], prices: dict[date, float] = RISE) -> pd.Series:
    """Return the month's contributions, its starting weight in X and X's return in it."""
    found, history, _ = _run(transactions, prices)
    month = monthly_contributions(found, [A, B])
    own = holding_returns(
        month, history, transactions, {X: price_series(prices)}, eur_only, max_price_age_days=0
    )
    row = month.parts.iloc[0].copy()
    assert month.opening is not None
    row["weight"], row["return"] = month.opening[X.code], own[X.code].iloc[0]
    row["total"] = month.returns.iloc[0]
    assert row[[X.code, "EUR", COSTS]].sum() == pytest.approx(row["total"], abs=1e-15)
    return row


def test_the_hand_month() -> None:
    bought = tx("m", M, K.BUY, isin=X, quantity=str(Decimal(100) / 102), price=money(102),
                fees=money(1))  # fmt: skip
    row = _month([*START, bought])
    assert row[X.code] == pytest.approx(0.02974)
    assert row["EUR"] == pytest.approx(0.0, abs=1e-15)
    assert row[COSTS] == pytest.approx(-0.001)
    assert row["total"] == pytest.approx(0.02874)
    assert row["weight"] == pytest.approx(0.8)
    assert row["return"] == pytest.approx(0.0353)
    assert row[X.code] - row["weight"] * row["return"] == pytest.approx(0.0015)


def test_nothing_done_leaves_no_moves() -> None:
    row = _month(START)
    assert row[X.code] == pytest.approx(0.8 * 0.0353)
    paid = tx("p", M, K.DIVIDEND, isin=X, amount=money(8))  # 1 a unit, kept in cash
    row = _month([*START, paid])
    assert row["return"] == pytest.approx(0.0353 + 0.01)
    assert row[X.code] == pytest.approx(0.8 * 0.0453)


def test_a_deposit_dilutes_and_is_no_return() -> None:
    """1,000 more at mid-month: 16/1,000, then 12.24/2,016 on what grew by 1.6 %."""
    row = _month([*START, tx("m", M, K.DEPOSIT, amount=money(1000))])
    # At the start of the day: 16/2,000 on that day, then 12.24/2,016, grown by 0.8 %.
    assert row[X.code] == pytest.approx(16 / 2000 + 12.24 / 2016 * (1 + 16 / 2000))
    found, _, valuation = _run([*START, tx("m", M, K.DEPOSIT, amount=money(1000))], RISE,
                               FlowTiming.END_OF_DAY)  # fmt: skip
    assert valuation.totals[M] == Decimal(2016)
    month = monthly_contributions(found, [A, B])  # the first close is the day of the first deposit
    assert month.parts[X.code].iloc[0] == pytest.approx(16 / 1000 + 12.24 / 2016 * 1.016)


def test_a_sale_in_the_middle_keeps_the_fund_s_whole_month() -> None:
    sold = tx("s", M, K.SELL, isin=X, quantity="8", price=money(102), fees=money(2),
              taxes=money(1))  # fmt: skip
    row = _month([*START, sold])
    assert row[X.code] == pytest.approx(0.016)
    assert row[COSTS] == pytest.approx(-0.003)
    assert row["return"] == pytest.approx(0.0353)  # what it would have done
    gone = _month([*START, sold], {A: 100.0, M: 102.0, B: float("nan")})
    assert gone["return"] == pytest.approx(0.02)  # its last price


def test_a_trade_away_from_the_closing_price_is_a_gain_of_the_day() -> None:
    cheap = tx("m", M, K.BUY, isin=X, quantity="1", price=money(100))
    assert _month([*START, cheap])[X.code] == pytest.approx((16 + 2 + 9 * 1.53) / 1000)


def test_a_split_changes_nothing() -> None:
    halved = {A: 100.0, M: 51.0, B: 51.765}
    row = _month([*START, tx("s", M, K.SPLIT, isin=X, quantity="2")], halved)
    assert row["return"] == pytest.approx(0.0353)
    assert row[X.code] == pytest.approx(0.8 * 0.0353)


def test_interest_and_a_fee_on_its_own() -> None:
    row = _month([*START, tx("i", M, K.INTEREST, amount=money(3), taxes=money(1)),
                  tx("f", B, K.FEE, amount=money(5))])  # fmt: skip
    assert row["EUR"] == pytest.approx(0.002)
    assert row[COSTS] == pytest.approx(-0.005)


def test_a_transfer_in_brings_no_gain() -> None:
    came = tx("t", M, K.TRANSFER_IN, isin=X, quantity="10", price=money(102), cost=money(50))
    row = _month([*START, came])
    assert row[X.code] == pytest.approx(16 / 2020 + 18 * 1.53 / 2036 * (1 + 16 / 2020))
    left = tx("t", M, K.TRANSFER_OUT, isin=X, quantity="4", price=money(102))
    row = _month([*START, left])
    assert row[X.code] == pytest.approx(16 / 592 + 4 * 1.53 / 608 * (1 + 16 / 592))


def test_what_cannot_be_linked_is_refused() -> None:
    out = [
        tx("s", M, K.SELL, isin=X, quantity="8", price=money(102)),
        tx("w", M, K.WITHDRAWAL, amount=money(1016)),
        tx("n", B, K.DEPOSIT, amount=money(100)),
    ]
    found, _, _ = _run([*START, *out], RISE)
    with pytest.raises(ValidationError, match="emptied between 2026-01-30 and 2026-02-27"):
        monthly_contributions(found, [A, B])
    with pytest.raises(ValidationError, match="is not a valuation date"):
        monthly_contributions(found, [A, date(2026, 2, 26)])
    with pytest.raises(ValidationError, match="two closes or more"):
        monthly_contributions(found, [A])
    history = replay([tx("d", date(2026, 2, 2), K.DEPOSIT, amount=money(1))], base=EUR,
                     to_base=eur_only)  # fmt: skip
    valuation = value_portfolio(history, {}, eur_only, dates=[A, B], max_price_age_days=0)
    with pytest.raises(ValidationError, match="on a valuation date"):
        period_contributions(history, valuation, eur_only, flow_timing=FlowTiming.START_OF_DAY)


def _busy(rng: np.random.Generator) -> tuple[list[Transaction], dict[date, str], pd.DataFrame]:
    """Return four months of invented trades in two accounts, two currencies, with a split."""
    days = pd.bdate_range("2025-12-31", "2026-04-30")
    walk = np.cumprod(1.0 + rng.normal(0.0005, 0.01, (len(days), 3)), axis=0)
    split = days.get_loc(pd.Timestamp("2026-03-10"))
    prices = pd.DataFrame(walk[:, :2] * [100.0, 50.0], index=days, columns=[X.code, Y.code])
    prices.iloc[split:, 1] /= 2.0
    prices = prices.round(4)
    rates = {d.date(): f"{1.1 * w:.4f}" for d, w in zip(days, walk[:, 2], strict=True)}
    zero = money(0, "USD")
    start = days[0].date()
    out = [
        tx("a0", start, K.DEPOSIT, amount=money(50000)),
        tx("a1", start, K.FX_CONVERSION, amount=money(20000), fx_counter=money(21900, "USD"),
           fees=money(3)),
        tx("a2", start, K.BUY, isin=X, quantity="200", price=money("99.5"), fees=money(4)),
        tx("a3", start, K.BUY, isin=Y, quantity="150", price=money(50, "USD"),
           fees=money(2, "USD"), taxes=zero),
        tx("b0", start, K.DEPOSIT, amount=money(9000), account="two"),
        tx("b1", start, K.BUY, isin=X, quantity="50", price=money(100), account="two"),
    ]  # fmt: skip
    sat = date(2026, 1, 17)  # no price that day
    later = [
        (date(2026, 1, 15), "c", K.DIVIDEND, {"isin": Y, "amount": money(60, "USD"),
                                             "taxes": money(9, "USD"), "fees": zero}),
        (sat, "d", K.BUY, {"isin": X, "quantity": "10", "price": money(101), "fees": money(1)}),
        (date(2026, 2, 4), "e", K.SELL, {"isin": Y, "quantity": "40", "price": money(49, "USD"),
                                        "fees": money(2, "USD"), "taxes": money(5, "USD")}),
        (date(2026, 2, 18), "f", K.INTEREST, {"amount": money(7, "USD"), "fees": zero,
                                             "taxes": money(1, "USD")}),
        (date(2026, 2, 27), "g", K.DEPOSIT, {"amount": money(4000)}),
        (date(2026, 3, 10), "h", K.SPLIT, {"isin": Y, "quantity": "2"}),
        (date(2026, 3, 12), "i", K.TRANSFER_IN, {"isin": Y, "quantity": "30", "account": "two",
                                                "price": money(26, "USD"),
                                                "cost": money(20, "USD")}),
        (date(2026, 3, 19), "j", K.FX_CONVERSION, {"amount": money(3000, "USD"),
                                                  "fx_counter": money(2650)}),
        (date(2026, 4, 8), "k", K.WITHDRAWAL, {"amount": money(2500), "fees": money(1)}),
        (date(2026, 4, 9), "l", K.TRANSFER_OUT, {"isin": X, "quantity": "50", "account": "two",
                                                "price": money(102)}),
        (date(2026, 4, 20), "m", K.TAX, {"amount": money(12)}),
    ]  # fmt: skip
    return [*out, *(tx(name, day, kind, **kw) for day, name, kind, kw in later)], rates, prices  # type: ignore[arg-type]


@pytest.mark.parametrize("timing", list(FlowTiming))
def test_the_parts_are_the_report_s_own_return(
    rng: np.random.Generator, timing: FlowTiming
) -> None:
    transactions, rates, frame = _busy(rng)
    convert = FixedRates(rates)
    history = replay(transactions, base=EUR, to_base=convert)
    dates = [d.date() for d in pd.DatetimeIndex(frame.index)]
    closing = {i: dict(zip(dates, frame[i.code].tolist(), strict=True)) for i in (X, Y)}
    series = {X: price_series(closing[X]), Y: price_series(closing[Y], USD)}
    valuation = value_portfolio(history, series, convert, dates=dates, max_price_age_days=3)
    found = period_contributions(history, valuation, convert, flow_timing=timing)
    twr = time_weighted_returns(valuation, external_flows_by_date(history), flow_timing=timing)
    pd.testing.assert_index_equal(found.returns.index, twr.returns.index)
    assert found.returns.tolist() == pytest.approx(twr.returns.tolist(), abs=1e-14)
    assert found.parts.sum(axis=1).tolist() == pytest.approx(twr.returns.tolist(), abs=1e-14)
    assert found.weights.sum(axis=1).tolist() == pytest.approx([1.0] * len(dates))
    assert list(found.parts.columns) == ["EUR", X.code, Y.code, "USD", COSTS]

    # Money: each part times its capital is the ledger's own profit and loss
    first, last = dates[0], dates[-1]
    flows = external_flows_by_date(history)
    totals = [Decimal(0), *valuation.totals.values()]
    capital = pd.Series(
        [
            float(before + (flows.get(d, Decimal(0)) if timing is FlowTiming.START_OF_DAY else 0))
            for d, before in zip(dates, totals, strict=False)
        ],
        index=frame.index,
    )
    earned = found.parts.iloc[1:] if timing is FlowTiming.START_OF_DAY else found.parts
    gained = earned.mul(capital.reindex(earned.index), axis=0).sum()
    whole = pnl_breakdown(history, valuation, convert, start=first, end=last)
    by_position = contribution_by_position(history, valuation, convert, start=first, end=last)
    charges = {
        code: float(sum(c.amount_base for c in history.trade_charges
                        if c.isin.code == code and c.trade_date > first))
        for code in (X.code, Y.code)
    }  # fmt: skip
    for code in (X.code, Y.code):
        booked = float(sum(v for (_, i), v in by_position.items() if i.code == code))
        assert gained[code] == pytest.approx(booked + charges[code], abs=1e-8)
    assert -gained[COSTS] == pytest.approx(float(whole.costs) + sum(charges.values()), abs=1e-8)
    interest = float(sum(i.net_base for i in history.income if i.isin is None))
    assert gained["USD"] + gained["EUR"] == pytest.approx(float(whole.cash_fx) + interest, abs=1e-8)
    assert gained.sum() == pytest.approx(float(whole.total), abs=1e-8)

    # Months: chained, they still add up, and the untouched one leaves no moves
    closes = [date(2025, 12, 31), date(2026, 1, 30), date(2026, 2, 27), date(2026, 3, 31),
              date(2026, 4, 30)]  # fmt: skip
    months = monthly_contributions(found, closes)
    grown = (1.0 + twr.returns).groupby(pd.DatetimeIndex(twr.returns.index).to_period("M")).prod()
    assert months.returns.tolist() == pytest.approx((grown.iloc[-4:] - 1.0).tolist(), abs=1e-14)
    assert months.parts.sum(axis=1).tolist() == pytest.approx(months.returns.tolist(), abs=1e-14)
    own = holding_returns(months, history, transactions, series, convert, max_price_age_days=3)
    for i, (a, b) in enumerate(pairwise(closes)):
        assert own[X.code].iloc[i] == pytest.approx(closing[X][b] / closing[X][a] - 1.0)
        if i in (1, 3):  # no income and no split
            rate = float(Decimal(rates[a]) / Decimal(rates[b]))
            assert own[Y.code].iloc[i] == pytest.approx(closing[Y][b] / closing[Y][a] * rate - 1.0)
    march = 2.0 * closing[Y][closes[3]] / closing[Y][closes[2]]  # the split's month
    fx = float(Decimal(rates[closes[2]]) / Decimal(rates[closes[3]]))
    assert own[Y.code].iloc[2] == pytest.approx(march * fx - 1.0)


def test_foreign_cash_earns_its_rate_and_its_interest() -> None:
    convert = FixedRates({A: "1.25", M: "1.25", B: "1.20"})
    transactions = [
        tx("d", A, K.DEPOSIT, amount=money(1000, "USD")),
        tx("i", M, K.INTEREST, amount=money(10, "USD")),
    ]
    history = replay(transactions, base=EUR, to_base=convert)
    valuation = value_portfolio(history, {}, convert, dates=[A, M, B], max_price_age_days=0)
    found = period_contributions(history, valuation, convert, flow_timing=FlowTiming.START_OF_DAY)
    month = monthly_contributions(found, [A, B])
    assert month.returns.iloc[0] == pytest.approx((1010 / 1.20) / (1000 / 1.25) - 1.0)
    own = holding_returns(month, history, transactions, {}, convert, max_price_age_days=0)
    assert own["USD"].iloc[0] == pytest.approx(1.25 / 1.20 - 1.0 + 0.01)


def test_a_series_that_stops_right_after_the_start() -> None:
    prices: dict[date, float] = {A: 100.0, A + timedelta(days=14): float("nan")}
    stopped = PriceSeries(price_series(prices).prices, EUR, price_series(prices).price_type)
    sold = tx("s", M, K.SELL, isin=X, quantity="8", price=Money(Decimal(100), EUR))
    history = replay([*START, sold], base=EUR, to_base=eur_only)
    valuation = value_portfolio(history, {X: stopped}, eur_only, dates=[A, M, B],
                                max_price_age_days=0)  # fmt: skip
    found = period_contributions(history, valuation, eur_only, flow_timing=FlowTiming.START_OF_DAY)
    month = monthly_contributions(found, [A, B])
    own = holding_returns(month, history, [*START, sold], {X: stopped}, eur_only,
                          max_price_age_days=0)  # fmt: skip
    assert own[X.code].iloc[0] == 0.0
